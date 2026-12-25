//! Private directory and `SQLite` database file hardening (`0700` dir / `0600` files on Unix,
//! owner-only ACLs on Windows, symlink refusal on all platforms).

use std::{
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::{Mutex, PoisonError},
};

use oms_platform_user::{canonicalize, home_dir, private};

use crate::error::StatsError;

/// Shared system directories whose permissions must never be mutated when a caller places a DB
/// directly inside them (for example `/tmp`).
const SHARED_DIRS: [&str; 6] = [
    "/",
    "/tmp",
    "/var/tmp",
    "/dev/shm",
    "/private/tmp",
    "/private/var/tmp",
];

/// `SQLite` journal and WAL sidecar suffixes that must be validated and hardened alongside the
/// main database file.
const SQLITE_SIDECAR_SUFFIXES: [&str; 3] = ["-wal", "-shm", "-journal"];

/// Process-wide guard held while atomically creating a private database file so closing the
/// temporary descriptor cannot interfere with POSIX locks held by another thread's `SQLite` handle.
static CREATE_FILE_LOCK: Mutex<()> = Mutex::new(());

/// Validate `path` and its `-wal`/`-shm`/`-journal` sidecars, refuse symlinks and non-regular
/// files, create missing private parent directories (`0o700` on Unix / owner-only ACL on Windows),
/// and pre-create a missing DB file as `0o600` before `SQLite` opens it.
pub(crate) fn prepare_private_sqlite_path(path: &Path) -> Result<(), StatsError> {
    let mut parent_existed = true;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            parent_existed = match fs::symlink_metadata(parent) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(StatsError::security_boundary(format!(
                            "refusing stats database inside symlinked directory `{}`",
                            parent.display()
                        )));
                    }
                    if !meta.file_type().is_dir() {
                        return Err(StatsError::invalid_input(
                            "db_path",
                            format!("parent `{}` is not a directory", parent.display()),
                        ));
                    }
                    true
                }
                Err(err) if err.kind() == ErrorKind::NotFound => false,
                Err(err) => {
                    return Err(StatsError::io(format!(
                        "failed to stat stats parent directory `{}`: {err}",
                        parent.display()
                    )));
                }
            };
        }
    }

    if parent_existed {
        let _ = validate_optional_regular_file(path, "stats database")?;
        validate_sqlite_sidecars(path)?;
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            if !parent_existed {
                private::create_dir_all(parent).map_err(|create_err| {
                    StatsError::io(format!(
                        "failed to create private stats directory `{}`: {create_err}",
                        parent.display()
                    ))
                })?;
            } else if !is_shared_dir(parent) {
                restrict_owned_dir(parent)?;
            }
        }
    }

    create_private_sqlite_file(path)?;
    validate_sqlite_sidecars(path)
}

/// Validate and harden the database file and any `SQLite` `-wal` / `-shm` / `-journal` sidecar
/// files to `0o600` (owner-only ACLs on Windows), failing closed on symlinks, non-regular files,
/// and non-`NotFound` filesystem errors.
pub(crate) fn harden_sqlite_db_files(path: &Path) -> Result<(), StatsError> {
    harden_sqlite_db_files_with(path, private::restrict_existing)
}

fn harden_sqlite_db_files_with<F>(path: &Path, mut restrict_fn: F) -> Result<(), StatsError>
where
    F: FnMut(&Path) -> std::io::Result<()>,
{
    if !validate_optional_regular_file(path, "stats database")? {
        return Err(StatsError::io(format!(
            "stats database `{}` does not exist",
            path.display()
        )));
    }
    restrict_fn(path).map_err(|err| map_restrict_error(path, "stats database", &err))?;

    for suffix in SQLITE_SIDECAR_SUFFIXES {
        let sidecar_path = sqlite_sidecar_path(path, suffix);
        if !validate_optional_regular_file(&sidecar_path, "stats database sidecar")? {
            continue;
        }
        match restrict_fn(&sidecar_path) {
            Ok(()) => {}
            Err(err) if err.kind() == ErrorKind::NotFound => {
                // SQLite may unlink a transient WAL/SHM/journal sidecar between stat and chmod.
            }
            Err(err) => {
                return Err(map_restrict_error(
                    &sidecar_path,
                    "stats database sidecar",
                    &err,
                ));
            }
        }
    }
    Ok(())
}

fn sqlite_sidecar_path(path: &Path, suffix: &str) -> PathBuf {
    let mut sidecar = path.as_os_str().to_os_string();
    sidecar.push(suffix);
    PathBuf::from(sidecar)
}

fn validate_sqlite_sidecars(path: &Path) -> Result<(), StatsError> {
    for suffix in SQLITE_SIDECAR_SUFFIXES {
        let sidecar_path = sqlite_sidecar_path(path, suffix);
        let _ = validate_optional_regular_file(&sidecar_path, "stats database sidecar")?;
    }
    Ok(())
}

fn validate_optional_regular_file(path: &Path, role: &str) -> Result<bool, StatsError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(StatsError::security_boundary(format!(
                    "refusing to use symlinked {role} `{}`",
                    path.display()
                )));
            }
            if meta.file_type().is_dir() {
                return Err(StatsError::invalid_input(
                    "db_path",
                    format!("`{}` is a directory, not a {role}", path.display()),
                ));
            }
            if !meta.file_type().is_file() {
                return Err(StatsError::invalid_input(
                    "db_path",
                    format!("`{}` is not a regular file for {role}", path.display()),
                ));
            }
            Ok(true)
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(StatsError::io(format!(
            "failed to stat {role} `{}`: {err}",
            path.display()
        ))),
    }
}

fn map_restrict_error(path: &Path, role: &str, err: &std::io::Error) -> StatsError {
    if err.kind() == ErrorKind::InvalidInput
        && (fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink())
            || err.to_string().contains("is a symlink"))
    {
        return StatsError::security_boundary(format!(
            "refusing to restrict symlinked {role} `{}`: {err}",
            path.display()
        ));
    }
    StatsError::io(format!(
        "failed to restrict {role} permissions on `{}`: {err}",
        path.display()
    ))
}

fn is_shared_dir(dir: &Path) -> bool {
    let resolved = canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    resolved
        .to_str()
        .is_some_and(|dir_str| SHARED_DIRS.contains(&dir_str))
        || home_dir().is_some_and(|home| home == resolved)
}

fn restrict_owned_dir(dir: &Path) -> Result<(), StatsError> {
    // On Windows, changing ACLs on an existing directory can propagate to unrelated files inside.
    if cfg!(windows) || !private::is_owned_by_user(dir).unwrap_or(false) {
        return Ok(());
    }
    private::restrict_existing(dir).map_err(|err| {
        StatsError::io(format!(
            "failed to restrict stats parent directory `{}`: {err}",
            dir.display()
        ))
    })
}

fn create_private_sqlite_file(path: &Path) -> Result<(), StatsError> {
    let _guard = CREATE_FILE_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    match private::create_new_file(path) {
        Ok(file) => {
            drop(file);
            Ok(())
        }
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {
            let _ = validate_optional_regular_file(path, "stats database")?;
            Ok(())
        }
        Err(err) => Err(StatsError::io(format!(
            "failed to create private stats database `{}`: {err}",
            path.display()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, io, io::ErrorKind, path::Path};

    use tempfile::TempDir;

    use super::{
        harden_sqlite_db_files, harden_sqlite_db_files_with, prepare_private_sqlite_path,
        sqlite_sidecar_path,
    };
    use crate::error::StatsError;

    #[test]
    fn harden_sqlite_db_files_tolerates_transient_sidecar_not_found_and_fails_on_other_errors() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("stats.db");
        let wal_path = sqlite_sidecar_path(&db_path, "-wal");
        let journal_path = sqlite_sidecar_path(&db_path, "-journal");
        fs::write(&db_path, b"").unwrap();
        fs::write(&wal_path, b"").unwrap();
        fs::write(&journal_path, b"").unwrap();

        // Transient NotFound on a sidecar is tolerated while the main DB is restricted.
        let transient_ok = harden_sqlite_db_files_with(&db_path, |target: &Path| {
            if target == wal_path || target == journal_path {
                Err(io::Error::new(ErrorKind::NotFound, "unlinked by sqlite"))
            } else {
                Ok(())
            }
        });
        assert!(transient_ok.is_ok());

        // Non-NotFound restrict error on a sidecar fails closed.
        let denied = harden_sqlite_db_files_with(&db_path, |target: &Path| {
            if target == journal_path {
                Err(io::Error::new(ErrorKind::PermissionDenied, "foreign owner"))
            } else {
                Ok(())
            }
        });
        assert!(matches!(denied, Err(StatsError::Io(_))));

        // Symlink refusal returned by restrict_existing maps to SecurityBoundary.
        let symlink_race = harden_sqlite_db_files_with(&db_path, |target: &Path| {
            if target == wal_path {
                Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    format!("`{}` is a symlink", target.display()),
                ))
            } else {
                Ok(())
            }
        });
        assert!(matches!(symlink_race, Err(StatsError::SecurityBoundary(_))));
    }

    #[cfg(unix)]
    #[test]
    fn harden_sqlite_db_files_restricts_journal_and_rejects_symlink_or_non_regular_sidecars() {
        use std::{
            os::unix::fs::{PermissionsExt, symlink},
            process::Command,
        };

        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("stats.db");
        fs::write(&db_path, b"").unwrap();
        fs::set_permissions(&db_path, fs::Permissions::from_mode(0o644)).unwrap();

        for suffix in ["-wal", "-shm", "-journal"] {
            let sidecar = sqlite_sidecar_path(&db_path, suffix);
            fs::write(&sidecar, b"data").unwrap();
            fs::set_permissions(&sidecar, fs::Permissions::from_mode(0o644)).unwrap();
        }

        harden_sqlite_db_files(&db_path).unwrap();

        assert_eq!(
            fs::symlink_metadata(&db_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        for suffix in ["-wal", "-shm", "-journal"] {
            let sidecar = sqlite_sidecar_path(&db_path, suffix);
            assert_eq!(
                fs::symlink_metadata(&sidecar).unwrap().permissions().mode() & 0o777,
                0o600,
                "expected 0o600 on {suffix}"
            );
            fs::remove_file(&sidecar).unwrap();
        }

        // Symlinked sidecars fail closed without modifying target permissions.
        let target = temp.path().join("outside.txt");
        fs::write(&target, b"keep").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o644)).unwrap();
        for suffix in ["-wal", "-shm", "-journal"] {
            let sidecar = sqlite_sidecar_path(&db_path, suffix);
            symlink(&target, &sidecar).unwrap();
            assert!(matches!(
                harden_sqlite_db_files(&db_path),
                Err(StatsError::SecurityBoundary(_))
            ));
            assert_eq!(
                fs::symlink_metadata(&target).unwrap().permissions().mode() & 0o777,
                0o644
            );
            fs::remove_file(&sidecar).unwrap();
        }

        // FIFO and directory sidecars fail closed instead of being silently skipped.
        let fifo_journal = sqlite_sidecar_path(&db_path, "-journal");
        let mkfifo_status = Command::new("mkfifo")
            .arg(&fifo_journal)
            .status()
            .expect("mkfifo should be available on Unix");
        assert!(mkfifo_status.success());
        assert!(matches!(
            harden_sqlite_db_files(&db_path),
            Err(StatsError::InvalidInput {
                field: "db_path",
                ..
            })
        ));
        fs::remove_file(&fifo_journal).unwrap();

        let dir_wal = sqlite_sidecar_path(&db_path, "-wal");
        fs::create_dir(&dir_wal).unwrap();
        assert!(matches!(
            harden_sqlite_db_files(&db_path),
            Err(StatsError::InvalidInput {
                field: "db_path",
                ..
            })
        ));
        fs::remove_dir(&dir_wal).unwrap();

        // prepare_private_sqlite_path also refuses non-regular DB files directly.
        assert!(matches!(
            prepare_private_sqlite_path(Path::new("/dev/null")),
            Err(StatsError::InvalidInput {
                field: "db_path",
                ..
            })
        ));
    }
}
