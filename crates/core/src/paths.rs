//! Platform-aware Chime directory resolution.
//!
//! On macOS/iOS every resource lives under `~/Library/Application Support/Chime`, preserving the
//! historical host layout. On Linux and other Unix targets Chime follows the XDG Base Directory
//! Specification:
//!
//! - configuration: `$XDG_CONFIG_HOME/chime` (fallback `~/.config/chime`)
//! - data (`user_store.db`, `dicts/`, `packs/`, `neural/`, `models/`, `variants.tsv`):
//!   `$XDG_DATA_HOME/chime` (fallback `~/.local/share/chime`)
//! - cache: `$XDG_CACHE_HOME/chime` (fallback `~/.cache/chime`)
//! - runtime sockets: `$XDG_RUNTIME_DIR/chime` (fallback `$XDG_CACHE_HOME/chime/run`)
//!
//! Hosts that inject an explicit layout (`chime_engine_new_with_dirs`) keep full control via
//! [`ChimePaths::from_data_dir`], which maps every directory back to that single injected root.

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

/// Resolved Chime config, data, cache, and runtime directories.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChimePaths {
    config: PathBuf,
    data: PathBuf,
    cache: PathBuf,
    runtime: PathBuf,
}

impl ChimePaths {
    /// Creates a path layout from explicit directories (useful for tests and host injection).
    #[must_use]
    pub const fn from_dirs(
        config_dir: PathBuf,
        data_dir: PathBuf,
        cache_dir: PathBuf,
        runtime_dir: PathBuf,
    ) -> Self {
        Self {
            config: config_dir,
            data: data_dir,
            cache: cache_dir,
            runtime: runtime_dir,
        }
    }

    /// Creates a compatibility layout where every directory resolves to `data_dir`.
    ///
    /// This matches the legacy `app_support_dir` injection contract used by
    /// `chime_engine_new_with_dirs` and keeps existing macOS layouts unchanged.
    #[must_use]
    pub fn from_data_dir(data_dir: &Path) -> Self {
        Self::from_dirs(
            data_dir.to_path_buf(),
            data_dir.to_path_buf(),
            data_dir.to_path_buf(),
            data_dir.to_path_buf(),
        )
    }

    /// Resolves the default path layout from the current process environment.
    #[must_use]
    pub fn resolve() -> Self {
        Self::resolve_from(|key| std::env::var_os(key))
    }

    fn resolve_from<F>(get: F) -> Self
    where
        F: Fn(&str) -> Option<OsString>,
    {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let support = get_nonempty(&get, "HOME").map_or_else(
                || std::env::temp_dir().join("Chime"),
                |home| {
                    PathBuf::from(home)
                        .join("Library")
                        .join("Application Support")
                        .join("Chime")
                },
            );
            Self::from_data_dir(&support)
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let home = get_nonempty(&get, "HOME").map_or_else(std::env::temp_dir, PathBuf::from);
            let config_root =
                get_absolute(&get, "XDG_CONFIG_HOME").unwrap_or_else(|| home.join(".config"));
            let data_root = get_absolute(&get, "XDG_DATA_HOME")
                .unwrap_or_else(|| home.join(".local").join("share"));
            let cache_root =
                get_absolute(&get, "XDG_CACHE_HOME").unwrap_or_else(|| home.join(".cache"));
            let config_dir = config_root.join("chime");
            let data_dir = data_root.join("chime");
            let cache_dir = cache_root.join("chime");
            let runtime_dir = get_absolute(&get, "XDG_RUNTIME_DIR")
                .map_or_else(|| cache_dir.join("run"), |dir| dir.join("chime"));
            Self::from_dirs(config_dir, data_dir, cache_dir, runtime_dir)
        }
    }

    /// Returns the configuration directory (`config.toml` parent).
    #[must_use]
    pub fn config_dir(&self) -> &Path {
        &self.config
    }

    /// Returns the persistent data directory (`user_store.db`, `dicts/`, `packs/`, `neural/`).
    #[must_use]
    pub fn data_dir(&self) -> &Path {
        &self.data
    }

    /// Returns the cache directory.
    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache
    }

    /// Returns the runtime directory for per-user sockets and transient state.
    #[must_use]
    pub fn runtime_dir(&self) -> &Path {
        &self.runtime
    }

    /// Returns the path to `config.toml`.
    #[must_use]
    pub fn config_file(&self) -> PathBuf {
        self.config.join("config.toml")
    }

    /// Returns the path to the SQLite user store.
    #[must_use]
    pub fn user_store_file(&self) -> PathBuf {
        self.data.join("user_store.db")
    }

    /// Returns the directory containing user `.imedict` dictionaries.
    #[must_use]
    pub fn dicts_dir(&self) -> PathBuf {
        self.data.join("dicts")
    }

    /// Returns the directory containing installed `.imepack` cartridges.
    #[must_use]
    pub fn packs_dir(&self) -> PathBuf {
        self.data.join("packs")
    }

    /// Returns the directory containing user neural reranker weights.
    #[must_use]
    pub fn neural_dir(&self) -> PathBuf {
        self.data.join("neural")
    }

    /// Returns the root directory for optional downloaded models.
    #[must_use]
    pub fn models_dir(&self) -> PathBuf {
        self.data.join("models")
    }

    /// Returns the path to the user orthography variant table.
    #[must_use]
    pub fn variants_file(&self) -> PathBuf {
        self.data.join("variants.tsv")
    }

    /// Returns the Unix socket path shared with `Chime --rewrite-worker`.
    #[must_use]
    pub fn rewrite_worker_socket(&self) -> PathBuf {
        self.runtime.join("rewrite-worker.sock")
    }
}

fn get_nonempty<F>(get: &F, key: &str) -> Option<OsString>
where
    F: Fn(&str) -> Option<OsString>,
{
    get(key).filter(|value| !value.is_empty())
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn get_absolute<F>(get: &F, key: &str) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<OsString>,
{
    let path = PathBuf::from(get_nonempty(get, key)?);
    path.is_absolute().then_some(path)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> {
        let map: HashMap<String, OsString> = pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), OsString::from(*value)))
            .collect();
        move |key| map.get(key).cloned()
    }

    #[test]
    fn from_data_dir_maps_every_directory_to_single_root() {
        let paths = ChimePaths::from_data_dir(Path::new("/tmp/chime-test-root"));
        assert_eq!(paths.config_dir(), Path::new("/tmp/chime-test-root"));
        assert_eq!(paths.data_dir(), Path::new("/tmp/chime-test-root"));
        assert_eq!(paths.cache_dir(), Path::new("/tmp/chime-test-root"));
        assert_eq!(paths.runtime_dir(), Path::new("/tmp/chime-test-root"));
        assert_eq!(
            paths.config_file(),
            Path::new("/tmp/chime-test-root/config.toml")
        );
        assert_eq!(
            paths.user_store_file(),
            Path::new("/tmp/chime-test-root/user_store.db")
        );
        assert_eq!(
            paths.rewrite_worker_socket(),
            Path::new("/tmp/chime-test-root/rewrite-worker.sock")
        );
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    #[test]
    fn macos_paths_use_application_support_layout() {
        let paths = ChimePaths::resolve_from(lookup(&[("HOME", "/Users/alice")]));
        let expected = Path::new("/Users/alice/Library/Application Support/Chime");
        assert_eq!(paths.config_dir(), expected);
        assert_eq!(paths.data_dir(), expected);
        assert_eq!(paths.cache_dir(), expected);
        assert_eq!(paths.runtime_dir(), expected);
        assert_eq!(paths.config_file(), expected.join("config.toml"));
        assert_eq!(
            paths.rewrite_worker_socket(),
            expected.join("rewrite-worker.sock")
        );
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    #[test]
    fn linux_paths_respect_xdg_overrides() {
        let paths = ChimePaths::resolve_from(lookup(&[
            ("HOME", "/home/alice"),
            ("XDG_CONFIG_HOME", "/cfg"),
            ("XDG_DATA_HOME", "/data"),
            ("XDG_CACHE_HOME", "/cache"),
            ("XDG_RUNTIME_DIR", "/run/user/1000"),
        ]));
        assert_eq!(paths.config_dir(), Path::new("/cfg/chime"));
        assert_eq!(paths.data_dir(), Path::new("/data/chime"));
        assert_eq!(paths.cache_dir(), Path::new("/cache/chime"));
        assert_eq!(paths.runtime_dir(), Path::new("/run/user/1000/chime"));
        assert_eq!(
            paths.rewrite_worker_socket(),
            Path::new("/run/user/1000/chime/rewrite-worker.sock")
        );
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    #[test]
    fn linux_paths_fall_back_to_home_and_ignore_relative_xdg() {
        let paths = ChimePaths::resolve_from(lookup(&[
            ("HOME", "/home/alice"),
            ("XDG_CONFIG_HOME", "relative/config"),
            ("XDG_DATA_HOME", ""),
            ("XDG_CACHE_HOME", "relative/cache"),
            ("XDG_RUNTIME_DIR", ""),
        ]));
        assert_eq!(paths.config_dir(), Path::new("/home/alice/.config/chime"));
        assert_eq!(
            paths.data_dir(),
            Path::new("/home/alice/.local/share/chime")
        );
        assert_eq!(paths.cache_dir(), Path::new("/home/alice/.cache/chime"));
        assert_eq!(
            paths.runtime_dir(),
            Path::new("/home/alice/.cache/chime/run")
        );
        assert_eq!(
            paths.rewrite_worker_socket(),
            Path::new("/home/alice/.cache/chime/run/rewrite-worker.sock")
        );
    }

    #[test]
    fn with_paths_honors_separate_config_and_data_directories() {
        let config = tempfile::tempdir().expect("config tempdir");
        let data = tempfile::tempdir().expect("data tempdir");
        let paths = ChimePaths::from_dirs(
            config.path().to_path_buf(),
            data.path().to_path_buf(),
            data.path().join("cache"),
            data.path().join("run"),
        );
        let engine = crate::ChimeEngine::with_paths(&paths, None).expect("engine with paths");
        assert!(paths.config_file().is_file());
        assert!(paths.user_store_file().is_file());
        assert!(paths.dicts_dir().is_dir());
        assert!(paths.packs_dir().is_dir());
        assert!(!data.path().join("config.toml").exists());
        drop(engine);
    }
}
