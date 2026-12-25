//! Private directory and `SQLite` database file hardening (`0700` dir / `0600` files on Unix,
//! owner-only ACLs on Windows, symlink refusal on all platforms).

use std::{
    fs,
    io::ErrorKind,
    path::{Component, Path, PathBuf},
    sync::{Mutex, PoisonError},
};

use oms_platform_user::{canonicalize, home_dir, private};
use rusqlite::{Connection, OpenFlags};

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

/// Process-wide guard held while atomically creating and opening a private database file so
/// closing the temporary descriptor cannot interfere with POSIX locks held by another thread's
/// `SQLite` handle.
static CREATE_FILE_LOCK: Mutex<()> = Mutex::new(());

/// System-managed depth-1 symlinks on macOS (`/tmp -> private/tmp`, `/var -> private/var`,
/// `/etc -> private/etc`) that must be traversed when resolving standard system temp/data paths.
#[cfg(target_os = "macos")]
const MACOS_ROOT_SYSTEM_SYMLINKS: [&str; 3] = ["/tmp", "/var", "/etc"];

fn is_allowed_macos_system_symlink(path: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        path.to_str()
            .is_some_and(|raw| MACOS_ROOT_SYSTEM_SYMLINKS.contains(&raw))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = path;
        false
    }
}

/// Inspect every existing component of `dir`, refusing symlinks (except macOS depth-1 system
/// root symlinks) and non-directory ancestors. Returns `Ok(true)` if `dir` itself already exists,
/// or `Ok(false)` if `dir` (or a suffix of it) does not yet exist.
fn inspect_parent_ancestors(
    dir: &Path,
    role: &str,
    field: &'static str,
) -> Result<bool, StatsError> {
    let mut acc = PathBuf::new();
    for component in dir.components() {
        match component {
            Component::Prefix(_)
            | Component::RootDir
            | Component::CurDir
            | Component::ParentDir => {
                acc.push(component);
            }
            Component::Normal(segment) => {
                acc.push(segment);
                match fs::symlink_metadata(&acc) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            if !is_allowed_macos_system_symlink(&acc) {
                                return Err(StatsError::security_boundary(format!(
                                    "refusing {role} inside symlinked directory `{}`",
                                    acc.display()
                                )));
                            }
                        } else if !meta.file_type().is_dir() {
                            return Err(StatsError::invalid_input(
                                field,
                                format!("ancestor `{}` is not a directory", acc.display()),
                            ));
                        }
                    }
                    Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
                    Err(err) => {
                        return Err(StatsError::io(format!(
                            "failed to stat {role} directory `{}`: {err}",
                            acc.display()
                        )));
                    }
                }
            }
        }
    }
    Ok(true)
}

/// Create any missing components of `dir` one component at a time as trusted private directories,
/// refusing symlinked or non-directory ancestors along the entire path.
fn create_trusted_dir_components(
    dir: &Path,
    role: &str,
    field: &'static str,
) -> Result<(), StatsError> {
    let mut acc = PathBuf::new();
    for component in dir.components() {
        match component {
            Component::Prefix(_)
            | Component::RootDir
            | Component::CurDir
            | Component::ParentDir => {
                acc.push(component);
            }
            Component::Normal(segment) => {
                acc.push(segment);
                match fs::symlink_metadata(&acc) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            if !is_allowed_macos_system_symlink(&acc) {
                                return Err(StatsError::security_boundary(format!(
                                    "refusing {role} inside symlinked directory `{}`",
                                    acc.display()
                                )));
                            }
                        } else if !meta.file_type().is_dir() {
                            return Err(StatsError::invalid_input(
                                field,
                                format!("ancestor `{}` is not a directory", acc.display()),
                            ));
                        }
                    }
                    Err(err) if err.kind() == ErrorKind::NotFound => {
                        private::create_trusted_dir(&acc).map_err(|create_err| {
                            if create_err.kind() == ErrorKind::InvalidInput
                                && (fs::symlink_metadata(&acc)
                                    .is_ok_and(|meta| meta.file_type().is_symlink())
                                    || create_err.to_string().contains("is a symlink"))
                            {
                                StatsError::security_boundary(format!(
                                    "refusing {role} inside symlinked directory `{}`: {create_err}",
                                    acc.display()
                                ))
                            } else if create_err.kind() == ErrorKind::PermissionDenied {
                                StatsError::security_boundary(format!(
                                    "refusing {role} inside untrusted directory `{}`: {create_err}",
                                    acc.display()
                                ))
                            } else {
                                StatsError::io(format!(
                                    "failed to create private {role} directory `{}`: {create_err}",
                                    acc.display()
                                ))
                            }
                        })?;
                    }
                    Err(err) => {
                        return Err(StatsError::io(format!(
                            "failed to stat {role} directory `{}`: {err}",
                            acc.display()
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Validate all ancestors of `parent`, create any missing components privately, and enforce
/// owner-only directory trust on existing non-shared directories.
///
/// When `restrict_leaf` is `true`, an existing non-shared leaf parent on Unix is also tightened
/// to `0o700`.
pub(crate) fn prepare_trusted_parent_dir(
    parent: &Path,
    role: &str,
    field: &'static str,
    restrict_leaf: bool,
) -> Result<(), StatsError> {
    if parent.as_os_str().is_empty() {
        return Ok(());
    }
    let parent_existed = inspect_parent_ancestors(parent, role, field)?;
    finalize_trusted_parent_dir(parent, parent_existed, role, field, restrict_leaf)
}

fn finalize_trusted_parent_dir(
    parent: &Path,
    parent_existed: bool,
    role: &str,
    field: &'static str,
    restrict_leaf: bool,
) -> Result<(), StatsError> {
    if !parent_existed {
        create_trusted_dir_components(parent, role, field)?;
    } else if !is_shared_dir(parent) {
        enforce_trusted_existing_dir(parent, role, restrict_leaf)?;
    }
    let still_exists = inspect_parent_ancestors(parent, role, field)?;
    if !still_exists {
        return Err(StatsError::io(format!(
            "{role} parent directory `{}` vanished during preparation",
            parent.display()
        )));
    }
    Ok(())
}

/// Validate `path` and its `-wal`/`-shm`/`-journal` sidecars, refuse symlinks and non-regular
/// files across the full ancestor chain, create missing private parent directories (`0o700` on
/// Unix / owner-only ACL on Windows), enforce owner-only trust on existing non-shared parent
/// directories, canonicalize the verified parent directory, and pre-create a missing DB file as
/// `0o600` before `SQLite` opens it.
#[cfg(all(test, unix))]
fn prepare_private_sqlite_path(path: &Path) -> Result<PathBuf, StatsError> {
    let _guard = CREATE_FILE_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    prepare_private_sqlite_path_locked(path)
}

/// Prepare `path` privately and open a `SQLite` connection with `SQLITE_OPEN_NOFOLLOW` while
/// holding [`CREATE_FILE_LOCK`] so symlink races and concurrent descriptor closures cannot occur
/// between pre-creation and open.
///
/// Returns the opened connection alongside the resolved path (canonicalized verified parent
/// directory joined with the uncanonicalized leaf filename) for subsequent sidecar hardening.
pub(crate) fn open_private_sqlite_connection(
    path: &Path,
) -> Result<(Connection, PathBuf), StatsError> {
    let _guard = CREATE_FILE_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let open_path = prepare_private_sqlite_path_locked(path)?;

    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
        | OpenFlags::SQLITE_OPEN_CREATE
        | OpenFlags::SQLITE_OPEN_NO_MUTEX
        | OpenFlags::SQLITE_OPEN_NOFOLLOW;
    match Connection::open_with_flags(&open_path, flags) {
        Ok(conn) => Ok((conn, open_path)),
        Err(err) => {
            if fs::symlink_metadata(&open_path).is_ok_and(|meta| meta.file_type().is_symlink()) {
                return Err(StatsError::security_boundary(format!(
                    "refusing to open symlinked stats database `{}`",
                    open_path.display()
                )));
            }
            Err(StatsError::from_sqlite(&err))
        }
    }
}

fn prepare_private_sqlite_path_locked(path: &Path) -> Result<PathBuf, StatsError> {
    let file_name = path.file_name().ok_or_else(|| {
        StatsError::invalid_input(
            "db_path",
            format!(
                "stats database path `{}` has no valid file name",
                path.display()
            ),
        )
    })?;
    let parent = path.parent().filter(|dir| !dir.as_os_str().is_empty());

    let parent_existed = match parent {
        Some(dir) => inspect_parent_ancestors(dir, "stats database", "db_path")?,
        None => true,
    };

    if parent_existed {
        let _ = validate_optional_regular_file(path, "stats database")?;
        validate_sqlite_sidecars(path)?;
    }

    if let Some(dir) = parent {
        finalize_trusted_parent_dir(dir, parent_existed, "stats database", "db_path", true)?;
    }

    // Canonicalize only the verified parent directory (resolving macOS depth-1 OS symlinks such
    // as `/var -> /private/var` and stripping Windows `\\?\` prefixes) and join the uncanonicalized
    // leaf filename so `SQLITE_OPEN_NOFOLLOW`, file creation, and sidecar checks still reject leaf
    // and `-wal`/`-shm`/`-journal` symlinks fail-closed.
    let parent_dir = parent.unwrap_or_else(|| Path::new("."));
    let canonical_parent = canonicalize(parent_dir).map_err(|err| {
        StatsError::io(format!(
            "failed to canonicalize stats database parent directory `{}`: {err}",
            parent_dir.display()
        ))
    })?;
    let open_path = canonical_parent.join(file_name);

    create_private_sqlite_file_locked(&open_path)?;
    validate_sqlite_sidecars(&open_path)?;
    Ok(open_path)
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

fn enforce_trusted_existing_dir(
    dir: &Path,
    role: &str,
    restrict_leaf: bool,
) -> Result<(), StatsError> {
    if let Err(err) = private::check_owner_only(dir) {
        return Err(StatsError::security_boundary(format!(
            "refusing {role} inside untrusted directory `{}`: {err}",
            dir.display()
        )));
    }
    if restrict_leaf {
        #[cfg(unix)]
        {
            private::restrict_existing(dir).map_err(|err| {
                map_restrict_error(dir, &format!("{role} parent directory"), &err)
            })?;
        }
    }
    Ok(())
}

fn create_private_sqlite_file_locked(path: &Path) -> Result<(), StatsError> {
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
        canonicalize, harden_sqlite_db_files_with, open_private_sqlite_connection,
        sqlite_sidecar_path,
    };
    use crate::error::StatsError;

    #[test]
    fn open_private_sqlite_connection_canonicalizes_verified_parent_and_rejects_leaf_symlinks() {
        let temp = TempDir::new().unwrap();
        let nested_parent = temp.path().join("nested").join("stats-dir");
        let db_path = nested_parent.join("stats.db");

        let (conn, open_path) = open_private_sqlite_connection(&db_path).unwrap();
        let expected_open_path = canonicalize(&nested_parent).unwrap().join("stats.db");
        assert_eq!(open_path, expected_open_path);
        conn.close().unwrap();

        // Reopening an existing database returns the same canonicalized-parent path.
        let (reopened_conn, reopened_path) = open_private_sqlite_connection(&db_path).unwrap();
        assert_eq!(reopened_path, expected_open_path);
        reopened_conn.close().unwrap();

        // Paths with redundant parent traversal across verified real directories canonicalize the
        // parent while keeping the leaf filename intact.
        let sibling_dir = temp.path().join("nested").join("sibling");
        fs::create_dir_all(&sibling_dir).unwrap();
        let dotdot_path = sibling_dir.join("..").join("stats-dir").join("stats.db");
        let (dotdot_conn, dotdot_open_path) = open_private_sqlite_connection(&dotdot_path).unwrap();
        assert_eq!(dotdot_open_path, expected_open_path);
        dotdot_conn.close().unwrap();

        // Paths without a valid file name fail closed before touching SQLite.
        assert!(matches!(
            open_private_sqlite_connection(&temp.path().join("..")),
            Err(StatsError::InvalidInput {
                field: "db_path",
                ..
            })
        ));
        assert!(matches!(
            open_private_sqlite_connection(Path::new("")),
            Err(StatsError::InvalidInput {
                field: "db_path",
                ..
            })
        ));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            // Existing and dangling leaf symlinks fail closed inside a verified parent.
            let outside_target = temp.path().join("outside-target.db");
            fs::write(&outside_target, b"").unwrap();
            let linked_leaf = nested_parent.join("linked-leaf.db");
            symlink(&outside_target, &linked_leaf).unwrap();
            assert!(matches!(
                open_private_sqlite_connection(&linked_leaf),
                Err(StatsError::SecurityBoundary(_))
            ));

            let dangling_leaf = nested_parent.join("dangling-leaf.db");
            symlink(temp.path().join("missing-target.db"), &dangling_leaf).unwrap();
            assert!(matches!(
                open_private_sqlite_connection(&dangling_leaf),
                Err(StatsError::SecurityBoundary(_))
            ));

            // Non-OS symlinked ancestor directories remain rejected before canonicalization.
            let linked_ancestor = temp.path().join("linked-parent");
            symlink(&nested_parent, &linked_ancestor).unwrap();
            assert!(matches!(
                open_private_sqlite_connection(&linked_ancestor.join("stats.db")),
                Err(StatsError::SecurityBoundary(_))
            ));

            // Symlinked sidecars remain rejected fail-closed alongside a regular DB leaf.
            let sidecar_target = temp.path().join("outside-wal.tmp");
            fs::write(&sidecar_target, b"").unwrap();
            let wal_symlink = sqlite_sidecar_path(&db_path, "-wal");
            symlink(&sidecar_target, &wal_symlink).unwrap();
            assert!(matches!(
                open_private_sqlite_connection(&db_path),
                Err(StatsError::SecurityBoundary(_))
            ));
            fs::remove_file(&wal_symlink).unwrap();
        }
    }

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

        use super::{harden_sqlite_db_files, prepare_private_sqlite_path};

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
