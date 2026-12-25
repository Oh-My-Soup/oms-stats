//! Private directory and `SQLite` database file hardening (`0700` dir / `0600` files on Unix,
//! owner-only ACLs on Windows, symlink refusal on all platforms).

use std::{
    fs,
    io::ErrorKind,
    path::Path,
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

/// Process-wide guard held while atomically creating a private database file so closing the
/// temporary descriptor cannot interfere with POSIX locks held by another thread's `SQLite` handle.
static CREATE_FILE_LOCK: Mutex<()> = Mutex::new(());

/// Validate `path`, refuse symlinks, create missing private parent directories (`0o700` on Unix /
/// owner-only ACL on Windows), and pre-create a missing DB file as `0o600` before `SQLite` opens it.
pub(crate) fn prepare_private_sqlite_path(path: &Path) -> Result<(), StatsError> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(StatsError::security_boundary(format!(
                "refusing to open symlinked stats database `{}`",
                path.display()
            )));
        }
        if meta.file_type().is_dir() {
            return Err(StatsError::invalid_input(
                "db_path",
                format!("`{}` is a directory, not a database file", path.display()),
            ));
        }
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let existed = match fs::symlink_metadata(parent) {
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
                Err(err) if err.kind() == ErrorKind::NotFound => {
                    private::create_dir_all(parent).map_err(|create_err| {
                        StatsError::io(format!(
                            "failed to create private stats directory `{}`: {create_err}",
                            parent.display()
                        ))
                    })?;
                    false
                }
                Err(err) => {
                    return Err(StatsError::io(format!(
                        "failed to stat stats parent directory `{}`: {err}",
                        parent.display()
                    )));
                }
            };

            if existed && !is_shared_dir(parent) {
                restrict_owned_dir(parent)?;
            }
        }
    }

    create_private_sqlite_file(path)
}

/// Harden the database file and any `SQLite` `-wal` / `-shm` sidecar files to `0o600` (owner-only
/// ACLs on Windows).
pub(crate) fn harden_sqlite_db_files(path: &Path) -> Result<(), StatsError> {
    private::restrict_existing(path).map_err(|err| {
        StatsError::io(format!(
            "failed to restrict stats database permissions on `{}`: {err}",
            path.display()
        ))
    })?;

    for suffix in ["-wal", "-shm"] {
        let mut sidecar = path.as_os_str().to_os_string();
        sidecar.push(suffix);
        let sidecar_path = Path::new(&sidecar);
        if fs::symlink_metadata(sidecar_path).is_ok_and(|meta| meta.is_file()) {
            // Best-effort: SQLite may unlink a WAL/SHM sidecar between stat and chmod.
            if private::restrict_existing(sidecar_path).is_err() {
                // Intentionally ignored on transient sidecar disappearance.
            }
        }
    }
    Ok(())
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
        Err(err) if err.kind() == ErrorKind::AlreadyExists => Ok(()),
        Err(err) => Err(StatsError::io(format!(
            "failed to create private stats database `{}`: {err}",
            path.display()
        ))),
    }
}
