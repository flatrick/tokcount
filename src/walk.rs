use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Error, Result};
use ignore::WalkBuilder;

/// A discovered text-or-binary candidate file, with its path relative to the scan root.
pub struct Entry {
    pub rel: PathBuf,
    pub abs: PathBuf,
}

/// The files found, plus the errors for paths that could not be visited.
pub struct Walk {
    pub entries: Vec<Entry>,
    pub errors: Vec<Error>,
}

pub struct Options<'a> {
    pub root: &'a Path,
    pub no_ignore: bool,
    pub include_hidden: bool,
    /// Extra ignore file names with gitignore syntax, for example `.cursorignore`.
    /// Not applied with `no_ignore`.
    pub ignore_files: &'a [String],
    /// Directory levels to scan below `root`; 0 scans only the files directly in `root`.
    pub depth: Option<usize>,
}

pub enum FileContent {
    /// Contained a NUL byte in the first [`SNIFF_LEN`] bytes.
    Binary,
    Text(Vec<u8>),
}

const SNIFF_LEN: usize = 8192;

/// Walk `root`, returning regular files sorted by relative path.
///
/// Honors `.gitignore` (unless `no_ignore`) the way ripgrep does: only inside a git
/// repository. Hidden files are skipped unless `include_hidden`. `.git` directories below
/// `root` are always skipped. Symlinks are not followed and not counted. An unreadable path does not
/// stop the walk.
pub fn walk(opts: &Options) -> Walk {
    let mut builder = WalkBuilder::new(opts.root);
    builder
        .ignore(!opts.no_ignore)
        .git_ignore(!opts.no_ignore)
        .git_global(!opts.no_ignore)
        .git_exclude(!opts.no_ignore)
        .parents(!opts.no_ignore)
        .hidden(!opts.include_hidden)
        .follow_links(false)
        // The walker counts the files directly in the root as depth 1.
        .max_depth(opts.depth.map(|n| n.saturating_add(1)))
        .filter_entry(|e| e.file_name() != ".git");

    if !opts.no_ignore {
        for name in opts.ignore_files {
            builder.add_custom_ignore_filename(name);
        }
    }

    let mut entries = Vec::new();
    let mut errors = Vec::new();
    for result in builder.build() {
        let entry = match result {
            Ok(entry) => entry,
            Err(err) => {
                errors.push(Error::new(err).context("walk error"));
                continue;
            }
        };
        let path = entry.path();
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let rel = path
            .strip_prefix(opts.root)
            .expect("the walker yields only paths under its root")
            .to_path_buf();
        entries.push(Entry {
            rel,
            abs: path.to_path_buf(),
        });
    }
    entries.sort_by(|a, b| a.rel.cmp(&b.rel));
    Walk { entries, errors }
}

/// Read a file, sniffing the first 8 KiB for a NUL byte before reading the rest.
/// Returns [`FileContent::Binary`] for a sniffed binary without reading its full body.
pub fn read_file(path: &Path) -> Result<FileContent> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut head = vec![0u8; SNIFF_LEN];
    let mut filled = 0;
    while filled < SNIFF_LEN {
        let n = file
            .read(&mut head[filled..])
            .with_context(|| format!("reading {}", path.display()))?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    head.truncate(filled);
    if head.contains(&0) {
        return Ok(FileContent::Binary);
    }
    let mut bytes = head;
    file.read_to_end(&mut bytes)
        .with_context(|| format!("reading {}", path.display()))?;
    Ok(FileContent::Text(bytes))
}
