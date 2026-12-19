use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Error, Result};
use rayon::prelude::*;
use serde::Serialize;
use tiktoken::CoreBpe;

use crate::classify::Classifier;
use crate::walk::{self, FileContent};

/// Extension label for files with no usable dot-suffix (`Makefile`, `.gitignore`).
pub const NO_EXTENSION: &str = "(none)";

/// Lowercase suffix after the last `.` of the file name, or [`NO_EXTENSION`].
/// A leading dot does not count (`​.gitignore` has no extension).
pub fn extension_of(path: &Path) -> String {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    match name.rfind('.') {
        Some(i) if i > 0 => name[i..].to_lowercase(),
        _ => NO_EXTENSION.to_string(),
    }
}

/// Relative directory prefixes of `rel`, shallowest first, truncated to `max_depth`.
/// `docs/develop/x.md` at depth 2 -> `["docs", "docs/develop"]`.
pub fn dir_ancestors(rel: &Path, max_depth: usize) -> Vec<String> {
    let mut dirs = Vec::new();
    let mut cur = rel.parent();
    while let Some(p) = cur {
        if p.as_os_str().is_empty() {
            break;
        }
        dirs.push(p.to_string_lossy().into_owned());
        cur = p.parent();
    }
    dirs.reverse();
    dirs.truncate(max_depth);
    dirs
}

#[derive(Debug, Clone, Serialize)]
pub struct FileRecord {
    pub path: String,
    #[serde(skip)]
    pub ext: String,
    pub lines: usize,
    /// The largest count of [`FileRecord::counts`].
    pub tokens: usize,
    /// The smallest count of [`FileRecord::counts`]; only with more than one encoding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_min: Option<usize>,
    pub bytes: u64,
    pub chars: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// The rule that set `kind`: `builtin:<kind>`, `config:<n>`, or `cli:<n>`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind_source: Option<String>,
    /// One token count for each encoding, in the order of the encodings.
    #[serde(skip)]
    pub counts: Vec<usize>,
}

impl FileRecord {
    pub fn new(
        path: String,
        ext: String,
        lines: usize,
        bytes: u64,
        chars: usize,
        counts: Vec<usize>,
    ) -> Self {
        let (tokens, tokens_min) = max_min(&counts);
        FileRecord {
            path,
            ext,
            lines,
            tokens,
            tokens_min,
            bytes,
            chars,
            kind: None,
            kind_source: None,
            counts,
        }
    }
}

/// The largest count, and the smallest count if there is more than one count.
fn max_min(counts: &[usize]) -> (usize, Option<usize>) {
    let max = counts.iter().copied().max().unwrap_or(0);
    let min = (counts.len() > 1).then(|| counts.iter().copied().min().unwrap_or(0));
    (max, min)
}

/// Sums of [`FileRecord`] fields. Each encoding is summed on its own, then
/// `tokens` and `tokens_min` are the largest and smallest sum.
#[derive(Debug, Default, Serialize)]
pub struct Agg {
    pub files: usize,
    pub lines: usize,
    pub tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_min: Option<usize>,
    pub bytes: u64,
    pub chars: usize,
    #[serde(skip)]
    pub counts: Vec<usize>,
}

impl Agg {
    fn add(&mut self, record: &FileRecord) {
        self.files += 1;
        self.lines += record.lines;
        self.bytes += record.bytes;
        self.chars += record.chars;
        self.counts
            .resize(record.counts.len().max(self.counts.len()), 0);
        for (sum, n) in self.counts.iter_mut().zip(&record.counts) {
            *sum += n;
        }
        (self.tokens, self.tokens_min) = max_min(&self.counts);
    }
}

/// Estimate for a tokenizer that is not embedded: one token for each 4 characters.
pub fn chars_estimate(chars: usize) -> usize {
    chars.div_ceil(4)
}

/// Newline count, plus one for a last line without a newline.
pub fn line_count(bytes: &[u8]) -> usize {
    let newlines = bytes.iter().filter(|&&b| b == b'\n').count();
    newlines + usize::from(bytes.last().is_some_and(|&b| b != b'\n'))
}

#[derive(Debug, Default)]
pub struct Aggregates {
    pub totals: Agg,
    pub skipped_binaries: usize,
    /// The skipped binary files.
    pub binaries: Vec<BinaryRecord>,
    pub by_ext: BTreeMap<String, Agg>,
    /// Keyed by relative directory path; counts are subtree-cumulative (du-style).
    pub by_dir: BTreeMap<String, Agg>,
    /// Keyed by kind; files without a kind are not in it.
    pub by_kind: BTreeMap<String, Agg>,
    pub files: Vec<FileRecord>,
    /// One error for each path that could not be read; those paths are not counted.
    pub errors: Vec<Error>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BinaryRecord {
    pub path: String,
    pub bytes: u64,
}

pub enum Counted {
    File {
        record: FileRecord,
        dirs: Vec<String>,
    },
    Binary(BinaryRecord),
}

impl Aggregates {
    pub fn add(&mut self, counted: Counted) {
        match counted {
            Counted::Binary(record) => {
                self.skipped_binaries += 1;
                self.binaries.push(record);
            }
            Counted::File { record, dirs } => {
                self.totals.add(&record);
                self.by_ext
                    .entry(record.ext.clone())
                    .or_default()
                    .add(&record);
                for dir in dirs {
                    self.by_dir.entry(dir).or_default().add(&record);
                }
                if let Some(kind) = &record.kind {
                    self.by_kind.entry(kind.clone()).or_default().add(&record);
                }
                self.files.push(record);
            }
        }
    }
}

fn count_entry(
    entry: &walk::Entry,
    encs: &[&CoreBpe],
    classifier: &Classifier,
    max_depth: usize,
) -> Result<Counted> {
    let dirs = dir_ancestors(&entry.rel, max_depth);
    Ok(match walk::read_file(&entry.abs)? {
        FileContent::Binary => Counted::Binary(BinaryRecord {
            path: entry.rel.to_string_lossy().into_owned(),
            bytes: std::fs::metadata(&entry.abs).map_or(0, |m| m.len()),
        }),
        FileContent::Text(bytes) => {
            let text = String::from_utf8_lossy(&bytes);
            let ext = extension_of(&entry.rel);
            let lines = line_count(&bytes);
            let kind = classifier.classify(&entry.rel, &ext, &bytes, lines);
            let mut record = FileRecord::new(
                entry.rel.to_string_lossy().into_owned(),
                ext,
                lines,
                bytes.len() as u64,
                text.chars().count(),
                encs.iter().map(|enc| enc.count(&text)).collect(),
            );
            if let Some(kind) = kind {
                record.kind = Some(kind.kind);
                record.kind_source = Some(kind.source);
            }
            Counted::File { record, dirs }
        }
    })
}

/// Count every entry in parallel, then fold the results into [`Aggregates`].
/// A file that cannot be read goes to [`Aggregates::errors`].
pub fn count_all(
    entries: &[walk::Entry],
    encs: &[&CoreBpe],
    classifier: &Classifier,
    max_depth: usize,
) -> Aggregates {
    let outcomes: Vec<Result<Counted>> = entries
        .par_iter()
        .map(|entry| count_entry(entry, encs, classifier, max_depth))
        .collect();
    let mut agg = Aggregates::default();
    for outcome in outcomes {
        match outcome {
            Ok(counted) => agg.add(counted),
            Err(err) => agg.errors.push(err),
        }
    }
    agg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extension_extraction() {
        assert_eq!(extension_of(Path::new("a.b.cs")), ".cs");
        assert_eq!(extension_of(Path::new("README.md")), ".md");
        assert_eq!(extension_of(Path::new("A.B.CS")), ".cs");
        assert_eq!(extension_of(Path::new("Makefile")), NO_EXTENSION);
        assert_eq!(extension_of(Path::new(".gitignore")), NO_EXTENSION);
    }

    #[test]
    fn line_count_handles_a_missing_final_newline() {
        assert_eq!(line_count(b""), 0);
        assert_eq!(line_count(b"a\n"), 1);
        assert_eq!(line_count(b"a\nb"), 2);
        assert_eq!(line_count(b"\n\n"), 2);
    }

    #[test]
    fn dir_ancestors_shallowest_first_and_truncated() {
        let rel = Path::new("docs/develop/x.md");
        assert_eq!(dir_ancestors(rel, 2), vec!["docs", "docs/develop"]);
        assert_eq!(dir_ancestors(rel, 1), vec!["docs"]);
        assert!(dir_ancestors(Path::new("x.md"), 3).is_empty());
    }

    #[test]
    fn count_all_continues_after_a_read_error() {
        let tmp = tempfile::TempDir::new().unwrap();
        let entry = |name: &str| walk::Entry {
            rel: name.into(),
            abs: tmp.path().join(name),
        };
        std::fs::write(tmp.path().join("keep.txt"), "keep\n").unwrap();
        let enc = tiktoken::get_encoding("cl100k_base").unwrap();

        let agg = count_all(
            &[entry("gone.txt"), entry("keep.txt")],
            &[enc],
            &Classifier::default(),
            1,
        );

        assert_eq!(agg.totals.files, 1);
        assert_eq!(agg.files[0].path, "keep.txt");
        assert_eq!(agg.errors.len(), 1);
        assert!(format!("{:#}", agg.errors[0]).contains("gone.txt"));
    }

    #[test]
    fn many_encodings_sum_each_encoding_before_the_max_and_min() {
        let mut agg = Agg::default();
        let rec = |counts| FileRecord::new("f".into(), ".x".into(), 1, 1, 8, counts);
        agg.add(&rec(vec![10, 4]));
        agg.add(&rec(vec![1, 5]));
        // Sums: 11 and 9. A sum of the per-file max (15) would be too high.
        assert_eq!((agg.tokens, agg.tokens_min), (11, Some(9)));
        assert_eq!(agg.chars, 16);
        assert_eq!(rec(vec![3]).tokens_min, None);
        assert_eq!(chars_estimate(9), 3);
    }

    #[test]
    fn rollup_is_cumulative() {
        let mut agg = Aggregates::default();
        let mut add = |path: &str, ext: &str, tokens: usize, bytes: u64| {
            let rel = Path::new(path);
            agg.add(Counted::File {
                record: FileRecord::new(path.into(), ext.into(), 1, bytes, 0, vec![tokens]),
                dirs: dir_ancestors(rel, 2),
            });
        };
        add("a/x.cs", ".cs", 10, 100);
        add("a/b/y.cs", ".cs", 5, 50);
        add("z.md", ".md", 7, 70);
        agg.add(Counted::Binary(BinaryRecord {
            path: "blob.bin".into(),
            bytes: 7,
        }));

        assert_eq!(agg.totals.files, 3);
        assert_eq!(agg.totals.tokens, 22);
        assert_eq!(agg.totals.bytes, 220);
        assert_eq!(agg.totals.lines, 3);
        assert_eq!(agg.skipped_binaries, 1);
        assert_eq!(agg.by_ext[".cs"].files, 2);
        assert_eq!(agg.by_ext[".cs"].tokens, 15);
        assert_eq!(agg.by_ext[".md"].tokens, 7);
        assert_eq!(agg.by_dir["a"].files, 2);
        assert_eq!(agg.by_dir["a"].tokens, 15);
        assert_eq!(agg.by_dir["a/b"].files, 1);
        assert_eq!(agg.by_dir["a/b"].tokens, 5);
        assert_eq!(agg.by_dir.len(), 2);
        assert_eq!(agg.files.len(), 3);
    }
}
