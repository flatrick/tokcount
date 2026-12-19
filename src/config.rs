use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::report::Format;

/// The name of the repository configuration file.
pub const FILE_NAME: &str = ".tokcount.toml";

/// Saved defaults for CLI options. A CLI argument overrides each value.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub encoding: Option<String>,
    pub context: Option<u64>,
    pub depth: Option<usize>,
    pub files: Option<bool>,
    pub summary: Option<bool>,
    pub top: Option<usize>,
    pub format: Option<Format>,
    pub no_ignore: Option<bool>,
    pub include_hidden: Option<bool>,
    pub ignore_files: Option<Vec<String>>,
    pub flag_over: Option<usize>,
    pub harness: Option<String>,
    pub minified_line_length: Option<usize>,
    pub data_min_bytes: Option<u64>,
    /// Kind rules, in file order.
    #[serde(default)]
    pub kind: Vec<KindRule>,
}

/// A `[[kind]]` table: files that match `glob` get `kind`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KindRule {
    pub glob: String,
    pub kind: String,
}

/// Find the configuration file for a scan of `root`: the nearest [`FILE_NAME`] in
/// `root` or a parent directory, up to the git repository root.
/// Outside a git repository, only `root` itself is searched.
pub fn find(root: &Path) -> Option<PathBuf> {
    let repo = root.ancestors().find(|dir| dir.join(".git").exists());
    let Some(repo) = repo else {
        let path = root.join(FILE_NAME);
        return path.is_file().then_some(path);
    };
    root.ancestors()
        .take_while(|dir| dir.starts_with(repo))
        .map(|dir| dir.join(FILE_NAME))
        .find(|path| path.is_file())
}

pub fn load(path: &Path) -> Result<Config> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_stops_at_the_repository_root() {
        let tmp = tempfile::TempDir::new().unwrap();
        let repo = tmp.path().join("repo");
        let sub = repo.join("a/b");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir(repo.join(".git")).unwrap();
        // Above the repository: must not be found.
        std::fs::write(tmp.path().join(FILE_NAME), "").unwrap();
        assert_eq!(find(&sub), None);

        std::fs::write(repo.join(FILE_NAME), "").unwrap();
        assert_eq!(find(&sub), Some(repo.join(FILE_NAME)));

        std::fs::write(sub.join(FILE_NAME), "").unwrap();
        assert_eq!(find(&sub), Some(sub.join(FILE_NAME)));
    }

    #[test]
    fn find_outside_a_repository_searches_only_the_root() {
        let tmp = tempfile::TempDir::new().unwrap();
        let sub = tmp.path().join("a");
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(tmp.path().join(FILE_NAME), "").unwrap();
        assert_eq!(find(&sub), None);
        assert_eq!(find(tmp.path()), Some(tmp.path().join(FILE_NAME)));
    }

    #[test]
    fn load_reads_values_and_rejects_unknown_keys() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join(FILE_NAME);
        std::fs::write(&path, "encoding = \"generic\"\nformat = \"md\"\ntop = 5\n").unwrap();
        let config = load(&path).unwrap();
        assert_eq!(config.encoding.as_deref(), Some("generic"));
        assert_eq!(config.format, Some(Format::Md));
        assert_eq!(config.top, Some(5));

        std::fs::write(
            &path,
            "[[kind]]\nglob = \"vendor/**\"\nkind = \"vendored\"\n[[kind]]\nglob = \"*.lock\"\nkind = \"none\"\n",
        )
        .unwrap();
        let config = load(&path).unwrap();
        assert_eq!(config.kind.len(), 2);
        assert_eq!(config.kind[0].glob, "vendor/**");
        assert_eq!(config.kind[1].kind, "none");

        std::fs::write(&path, "[[kind]]\nglob = \"x\"\nknd = \"y\"\n").unwrap();
        assert!(load(&path).is_err());

        std::fs::write(&path, "tpo = 5\n").unwrap();
        let err = format!("{:#}", load(&path).unwrap_err());
        assert!(err.contains("tpo"), "{err}");
    }
}
