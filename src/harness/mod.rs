//! Agent harness profiles: what a harness hides from its file tools, and what it loads
//! into the context by itself.
//!
//! To add a harness, add a module that implements [`Harness`] and add it to [`by_name`]
//! and [`NAMES`].

pub mod claude;

use std::path::{Path, PathBuf};

use anyhow::Result;
use ignore::gitignore::{Gitignore, GitignoreBuilder};
use serde::Serialize;

/// The names that `--harness` accepts.
pub const NAMES: &[&str] = &["claude"];

pub fn by_name(name: &str) -> Option<Box<dyn Harness>> {
    match name {
        "claude" => Some(Box::new(claude::Claude)),
        _ => None,
    }
}

pub trait Harness {
    fn name(&self) -> &'static str;

    /// Rules that hide files from the harness's file tools. tokcount does not count those files.
    fn exclusions(&self, root: &Path) -> Result<Exclusions>;

    /// Files and file parts that the harness loads into the context by itself.
    /// `root` is the working directory of the harness session.
    fn context(&self, root: &Path, count: &dyn Fn(&str) -> usize) -> Vec<Item>;
}

/// When the harness loads an item.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Load {
    /// At the start of each session.
    Startup,
    /// Only when a task touches it.
    OnDemand,
}

impl Load {
    pub fn label(self) -> &'static str {
        match self {
            Load::Startup => "startup",
            Load::OnDemand => "on-demand",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Item {
    /// Relative to the scan root, or absolute outside it.
    pub path: String,
    /// What the harness loads from the file, for example `instructions` or `skill description`.
    pub part: &'static str,
    pub load: Load,
    pub tokens: usize,
}

/// Gitignore-style rules from the harness's settings.
#[derive(Default)]
pub struct Exclusions {
    matcher: Option<Gitignore>,
    /// The rules that tokcount applies, as written in the settings.
    pub rules: Vec<String>,
    /// Rules that tokcount cannot apply, with the reason.
    pub unsupported: Vec<String>,
}

impl Exclusions {
    /// Build from gitignore patterns relative to `root`. `rules` pairs each pattern with its source text.
    pub fn new(
        root: &Path,
        rules: Vec<(String, String)>,
        unsupported: Vec<String>,
    ) -> Result<Self> {
        let mut builder = GitignoreBuilder::new(root);
        let mut sources = Vec::new();
        for (pattern, source) in rules {
            builder.add_line(None, &pattern)?;
            sources.push(source);
        }
        Ok(Exclusions {
            matcher: Some(builder.build()?),
            rules: sources,
            unsupported,
        })
    }

    /// True if a rule hides the file at `rel` (relative to the scan root) or a parent directory.
    pub fn excludes(&self, rel: &Path) -> bool {
        self.matcher
            .as_ref()
            .is_some_and(|m| m.matched_path_or_any_parents(rel, false).is_ignore())
    }
}

/// `path` relative to `root` with `/` separators, or the full path outside `root`.
pub fn display_path(root: &Path, path: &Path) -> String {
    match path.strip_prefix(root) {
        Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
        Err(_) => path.display().to_string(),
    }
}

/// The nearest parent of `root` (or `root`) with a `.git` entry.
pub fn repo_root(root: &Path) -> Option<PathBuf> {
    root.ancestors()
        .find(|dir| dir.join(".git").exists())
        .map(Path::to_path_buf)
}

/// The result of a harness profile for one scan.
pub struct Report {
    pub name: &'static str,
    pub items: Vec<Item>,
    pub exclusions: Exclusions,
    /// Files that the walk found, but that the exclusions hide.
    pub excluded_files: usize,
}

impl Report {
    pub fn tokens(&self, load: Load) -> usize {
        self.items
            .iter()
            .filter(|i| i.load == load)
            .map(|i| i.tokens)
            .sum()
    }
}
