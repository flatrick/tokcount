use std::cmp::Reverse;
use std::path::Path;
use std::time::Duration;

use serde::Serialize;

use crate::count::{chars_estimate, Agg, Aggregates, BinaryRecord, FileRecord};
use crate::harness::{self, Load};

const TOOL: &str = env!("CARGO_PKG_NAME");
const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    /// Aligned columns for a terminal
    Text,
    /// GitHub-flavored Markdown tables
    Md,
    /// Tab-separated values
    Tsv,
    /// One JSON object
    Json,
}

/// The tables a report shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    /// Extension and directory tables.
    Tables,
    /// Only the file table.
    Files,
    /// Extension, directory, and file tables.
    Summary,
}

pub struct Meta<'a> {
    pub root: &'a Path,
    pub encoding: &'a str,
    /// The embedded encodings that `encoding` names, in count order.
    pub resolved: &'a [&'a str],
    /// Context window size for the `Ctx%` column.
    pub context: Option<u64>,
    /// The configuration file that was read.
    pub config: Option<&'a Path>,
    /// Mark files with more tokens than this.
    pub flag_over: Option<usize>,
    pub harness: Option<&'a harness::Report>,
    pub elapsed: Duration,
    pub depth: usize,
    pub view: View,
    pub top: Option<usize>,
}

/// Percent of `total`, rounded to one decimal.
fn share(tokens: usize, total: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    (tokens as f64 * 1000.0 / total as f64).round() / 10.0
}

struct Section {
    headers: Vec<&'static str>,
    rows: Vec<Vec<String>>,
    omitted: usize,
}

fn limit<T>(mut rows: Vec<T>, top: Option<usize>) -> (Vec<T>, usize) {
    let keep = top.unwrap_or(usize::MAX).min(rows.len());
    let omitted = rows.len() - keep;
    rows.truncate(keep);
    (rows, omitted)
}

/// Percent of the context window, rounded to one decimal.
fn context_share(tokens: usize, context: u64) -> f64 {
    (tokens as f64 * 1000.0 / context as f64).round() / 10.0
}

fn multi(meta: &Meta) -> bool {
    meta.resolved.len() > 1
}

/// Headers after the name column; `Files` only for aggregate rows.
fn headers(meta: &Meta, label: &'static str, files: bool) -> Vec<&'static str> {
    let mut h = vec![label];
    if files {
        h.push("Files");
    }
    h.extend(["Lines", "Tokens"]);
    if multi(meta) {
        h.push("Min");
    }
    h.push("%");
    if meta.context.is_some() {
        h.push("Ctx%");
    }
    h.push("Bytes");
    h
}

/// Cells in the order of [`headers`].
#[allow(clippy::too_many_arguments)]
fn cells(
    meta: &Meta,
    total: usize,
    name: &str,
    files: Option<usize>,
    lines: usize,
    tokens: usize,
    tokens_min: Option<usize>,
    bytes: u64,
) -> Vec<String> {
    let mut c = vec![name.to_string()];
    c.extend(files.map(|n| n.to_string()));
    c.extend([lines.to_string(), tokens.to_string()]);
    if multi(meta) {
        c.push(tokens_min.unwrap_or(tokens).to_string());
    }
    c.push(format!("{:.1}", share(tokens, total)));
    if let Some(context) = meta.context {
        c.push(format!("{:.1}", context_share(tokens, context)));
    }
    c.push(bytes.to_string());
    c
}

fn agg_section(label: &'static str, rows: Vec<(&str, &Agg)>, meta: &Meta, total: usize) -> Section {
    let (rows, omitted) = limit(rows, meta.top);
    Section {
        headers: headers(meta, label, true),
        rows: rows
            .iter()
            .map(|(name, a)| {
                cells(
                    meta,
                    total,
                    name,
                    Some(a.files),
                    a.lines,
                    a.tokens,
                    a.tokens_min,
                    a.bytes,
                )
            })
            .collect(),
        omitted,
    }
}

fn sections(meta: &Meta, agg: &Aggregates) -> Vec<Section> {
    let total = agg.totals.tokens;
    let mut out = Vec::new();
    if meta.view != View::Files {
        out.push(agg_section("Extension", extension_rows(agg), meta, total));
        if !agg.by_kind.is_empty() {
            out.push(agg_section("Kind", kind_rows(agg), meta, total));
        }
        if meta.depth > 0 {
            out.push(agg_section("Directory", directory_rows(agg), meta, total));
        }
    }
    if let Some(report) = meta.harness.filter(|r| !r.items.is_empty()) {
        let (rows, omitted) = limit(harness_rows(report), meta.top);
        out.push(Section {
            headers: vec!["Harness file", "Part", "Load", "Tokens"],
            rows: rows
                .iter()
                .map(|i| {
                    vec![
                        i.path.clone(),
                        i.part.to_string(),
                        i.load.label().to_string(),
                        i.tokens.to_string(),
                    ]
                })
                .collect(),
            omitted,
        });
    }
    if meta.view != View::Tables {
        let (rows, omitted) = limit(file_rows(agg), meta.top);
        // Optional columns appear only when they carry a value, to keep the report short.
        let show_kind = rows.iter().any(|f| f.kind.is_some());
        let mut headers = headers(meta, "File", false);
        if show_kind {
            headers.push("Kind");
        }
        if meta.flag_over.is_some() {
            headers.push("Over");
        }
        out.push(Section {
            headers,
            rows: rows
                .iter()
                .map(|f| {
                    let mut c = cells(
                        meta,
                        total,
                        &f.path,
                        None,
                        f.lines,
                        f.tokens,
                        f.tokens_min,
                        f.bytes,
                    );
                    if show_kind {
                        c.push(f.kind.clone().unwrap_or_else(|| "-".to_string()));
                    }
                    if let Some(limit) = meta.flag_over {
                        c.push(if f.tokens > limit { "yes" } else { "-" }.to_string());
                    }
                    c
                })
                .collect(),
            omitted,
        });
    }
    out
}

/// Startup items first, then tokens descending, then path ascending.
fn harness_rows(report: &harness::Report) -> Vec<&harness::Item> {
    let mut rows: Vec<_> = report.items.iter().collect();
    rows.sort_by_key(|i| (i.load, Reverse(i.tokens), i.path.as_str(), i.part));
    rows
}

fn harness_line(report: &harness::Report) -> String {
    let unsupported = match report.exclusions.unsupported.len() {
        0 => String::new(),
        n => format!(", {n} deny rules not applied"),
    };
    format!(
        "harness {}: {} tokens at startup, {} on demand, {} files hidden by deny rules{unsupported}",
        report.name,
        report.tokens(Load::Startup),
        report.tokens(Load::OnDemand),
        report.excluded_files,
    )
}

fn preamble(meta: &Meta, agg: &Aggregates) -> Vec<String> {
    let joined = meta.resolved.join(", ");
    let encoding = if multi(meta) {
        format!(
            "{} ({joined}; Tokens is the max, Min the min)",
            meta.encoding
        )
    } else if meta.encoding == joined {
        joined
    } else {
        format!("{} ({joined})", meta.encoding)
    };
    let unreadable = match agg.errors.len() {
        0 => String::new(),
        n => format!("{n} unreadable, "),
    };
    let tokens = match agg.totals.tokens_min {
        Some(min) => format!("{min}-{} tokens", agg.totals.tokens),
        None => format!("{} tokens", agg.totals.tokens),
    };
    let config = match meta.config {
        Some(path) => format!(" · config {}", path.display()),
        None => String::new(),
    };
    let context = match meta.context {
        Some(n) => format!(
            ", {:.1}% of a {n}-token context",
            context_share(agg.totals.tokens, n)
        ),
        None => String::new(),
    };
    let over = match meta.flag_over {
        Some(limit) => format!(
            ", {} files over {limit} tokens",
            agg.files.iter().filter(|f| f.tokens > limit).count()
        ),
        None => String::new(),
    };
    let mut lines = vec![
        format!(
            "{TOOL} {VERSION} · encoding {encoding} · root {}{config}",
            meta.root.display()
        ),
        format!(
            "{} files, {} lines, {tokens}{context}{over}, ~{} tokens at 4 chars/token, {} bytes, {} binaries skipped, {unreadable}{:.2}s elapsed",
            agg.totals.files,
            agg.totals.lines,
            chars_estimate(agg.totals.chars),
            agg.totals.bytes,
            agg.skipped_binaries,
            meta.elapsed.as_secs_f64()
        ),
    ];
    lines.extend(meta.harness.map(harness_line));
    lines
}

fn more(omitted: usize) -> String {
    match omitted {
        0 => String::new(),
        n => format!("+{n} more rows\n"),
    }
}

pub fn text_report(meta: &Meta, agg: &Aggregates) -> String {
    let mut out = preamble(meta, agg).join("\n") + "\n";
    for section in sections(meta, agg) {
        out.push('\n');
        out.push_str(&render_table(&section.headers, &section.rows));
        out.push_str(&more(section.omitted));
    }
    out
}

pub fn markdown_report(meta: &Meta, agg: &Aggregates) -> String {
    let mut out = preamble(meta, agg).join("  \n") + "\n";
    let line = |cells: &[&str]| format!("| {} |\n", cells.join(" | "));
    for section in sections(meta, agg) {
        out.push('\n');
        out.push_str(&line(&section.headers));
        let rule: Vec<_> = (0..section.headers.len())
            .map(|i| if i == 0 { "---" } else { "--:" })
            .collect();
        out.push_str(&line(&rule));
        for row in &section.rows {
            let cells: Vec<_> = row.iter().map(|c| c.replace('|', "\\|")).collect();
            out.push_str(&line(&cells.iter().map(String::as_str).collect::<Vec<_>>()));
        }
        if section.omitted > 0 {
            out.push('\n');
            out.push_str(&more(section.omitted));
        }
    }
    out
}

pub fn tsv_report(meta: &Meta, agg: &Aggregates) -> String {
    let mut out: String = preamble(meta, agg)
        .iter()
        .map(|l| format!("# {l}\n"))
        .collect();
    for section in sections(meta, agg) {
        out.push('\n');
        out.push_str(&section.headers.join("\t"));
        out.push('\n');
        for row in &section.rows {
            out.push_str(&row.join("\t"));
            out.push('\n');
        }
        if section.omitted > 0 {
            out.push_str(&format!("# {}", more(section.omitted)));
        }
    }
    out
}

/// Tokens descending, then kind ascending.
fn kind_rows(agg: &Aggregates) -> Vec<(&str, &Agg)> {
    let mut rows: Vec<_> = agg.by_kind.iter().map(|(k, v)| (k.as_str(), v)).collect();
    rows.sort_by_key(|&(kind, a)| (Reverse(a.tokens), kind));
    rows
}

/// Tokens descending, then extension ascending for determinism.
fn extension_rows(agg: &Aggregates) -> Vec<(&str, &Agg)> {
    let mut rows: Vec<_> = agg.by_ext.iter().map(|(k, v)| (k.as_str(), v)).collect();
    rows.sort_by_key(|&(ext, a)| (Reverse(a.tokens), ext));
    rows
}

/// Shallowest first, then tokens descending, then path ascending.
fn directory_rows(agg: &Aggregates) -> Vec<(&str, &Agg)> {
    let mut rows: Vec<_> = agg.by_dir.iter().map(|(k, v)| (k.as_str(), v)).collect();
    rows.sort_by_key(|&(dir, a)| (depth_of(dir), Reverse(a.tokens), dir));
    rows
}

/// Tokens descending, then path ascending.
fn file_rows(agg: &Aggregates) -> Vec<&FileRecord> {
    let mut rows: Vec<_> = agg.files.iter().collect();
    rows.sort_by_key(|&f| (Reverse(f.tokens), f.path.as_str()));
    rows
}

fn depth_of(dir: &str) -> usize {
    dir.split('/').count()
}

fn render_table(headers: &[&str], rows: &[Vec<String>]) -> String {
    let mut widths: Vec<_> = headers.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = (*width).max(cell.chars().count());
        }
    }
    let mut out = render_row(headers, &widths);
    for row in rows {
        let cells: Vec<_> = row.iter().map(String::as_str).collect();
        out.push_str(&render_row(&cells, &widths));
    }
    out
}

/// First column left-aligned, the rest right-aligned; two-space column gaps.
fn render_row(cells: &[&str], widths: &[usize]) -> String {
    let mut line = String::new();
    for (i, (cell, &width)) in cells.iter().zip(widths).enumerate() {
        if i == 0 {
            line.push_str(&format!("{cell:<width$}"));
        } else {
            line.push_str(&format!("  {cell:>width$}"));
        }
    }
    line.push('\n');
    line
}

#[derive(Serialize)]
struct JsonReport<'a> {
    tool: &'static str,
    version: &'static str,
    root: String,
    encoding: &'a str,
    /// The resolved encodings, comma-separated.
    encoding_resolved: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    context: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    config: Option<String>,
    elapsed_ms: u64,
    totals: Totals<'a>,
    by_extension: Vec<ExtRow<'a>>,
    by_kind: Vec<KindRow<'a>>,
    by_directory: Vec<DirRow<'a>>,
    files: Vec<FileRow<'a>>,
    /// Skipped binary files, largest first.
    binaries: Vec<&'a BinaryRecord>,
    omitted: Omitted,
    #[serde(skip_serializing_if = "Option::is_none")]
    harness: Option<HarnessJson<'a>>,
}

#[derive(Serialize)]
struct HarnessJson<'a> {
    name: &'static str,
    startup_tokens: usize,
    on_demand_tokens: usize,
    /// Files that the walk found but that the harness's deny rules hide; not counted.
    excluded_files: usize,
    rules: &'a [String],
    unsupported_rules: &'a [String],
    items: Vec<&'a harness::Item>,
    omitted_items: usize,
}

#[derive(Serialize)]
struct Totals<'a> {
    files: usize,
    lines: usize,
    tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    tokens_min: Option<usize>,
    /// Token count for each encoding; only with more than one encoding.
    #[serde(skip_serializing_if = "Option::is_none")]
    by_encoding: Option<std::collections::BTreeMap<&'a str, usize>>,
    #[serde(flatten)]
    shares: Shares,
    chars: usize,
    /// One token for each 4 characters: an estimate for a tokenizer that is not embedded.
    chars_estimate: usize,
    bytes: u64,
    skipped_binaries: usize,
    skipped_errors: usize,
}

#[derive(Serialize)]
struct Shares {
    share: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    context_share: Option<f64>,
}

fn shares(meta: &Meta, tokens: usize, total: usize) -> Shares {
    Shares {
        share: share(tokens, total),
        context_share: meta.context.map(|n| context_share(tokens, n)),
    }
}

/// Rows that `--top` removed from each array.
#[derive(Serialize)]
struct Omitted {
    by_extension: usize,
    by_kind: usize,
    by_directory: usize,
    files: usize,
    binaries: usize,
}

#[derive(Serialize)]
struct ExtRow<'a> {
    ext: &'a str,
    #[serde(flatten)]
    agg: &'a Agg,
    #[serde(flatten)]
    shares: Shares,
}

#[derive(Serialize)]
struct KindRow<'a> {
    kind: &'a str,
    #[serde(flatten)]
    agg: &'a Agg,
    #[serde(flatten)]
    shares: Shares,
}

#[derive(Serialize)]
struct DirRow<'a> {
    path: &'a str,
    depth: usize,
    #[serde(flatten)]
    agg: &'a Agg,
    #[serde(flatten)]
    shares: Shares,
}

#[derive(Serialize)]
struct FileRow<'a> {
    #[serde(flatten)]
    file: &'a FileRecord,
    #[serde(flatten)]
    shares: Shares,
    /// Tokens for each byte, rounded to three decimals. A high value means dense content.
    tokens_per_byte: f64,
    /// More tokens than `--flag-over`; only with `--flag-over`.
    #[serde(skip_serializing_if = "Option::is_none")]
    over: Option<bool>,
}

fn tokens_per_byte(tokens: usize, bytes: u64) -> f64 {
    if bytes == 0 {
        return 0.0;
    }
    (tokens as f64 * 1000.0 / bytes as f64).round() / 1000.0
}

/// `--top` limits each array; `omitted` gives the number of rows removed.
/// The view does not apply: JSON always carries the extension, directory, and file arrays.
pub fn json_report(meta: &Meta, agg: &Aggregates) -> String {
    let total = agg.totals.tokens;
    let (exts, omitted_exts) = limit(extension_rows(agg), meta.top);
    let (kinds, omitted_kinds) = limit(kind_rows(agg), meta.top);
    let (dirs, omitted_dirs) = limit(directory_rows(agg), meta.top);
    let (files, omitted_files) = limit(file_rows(agg), meta.top);
    let mut binaries: Vec<_> = agg.binaries.iter().collect();
    binaries.sort_by_key(|b| (Reverse(b.bytes), b.path.as_str()));
    let (binaries, omitted_binaries) = limit(binaries, meta.top);
    let report = JsonReport {
        tool: TOOL,
        version: VERSION,
        root: meta.root.display().to_string(),
        encoding: meta.encoding,
        encoding_resolved: meta.resolved.join(","),
        context: meta.context,
        config: meta.config.map(|p| p.display().to_string()),
        elapsed_ms: meta.elapsed.as_millis() as u64,
        totals: Totals {
            files: agg.totals.files,
            lines: agg.totals.lines,
            tokens: total,
            tokens_min: agg.totals.tokens_min,
            by_encoding: multi(meta).then(|| {
                meta.resolved
                    .iter()
                    .copied()
                    .zip(agg.totals.counts.iter().copied())
                    .collect()
            }),
            shares: shares(meta, total, total),
            chars: agg.totals.chars,
            chars_estimate: chars_estimate(agg.totals.chars),
            bytes: agg.totals.bytes,
            skipped_binaries: agg.skipped_binaries,
            skipped_errors: agg.errors.len(),
        },
        by_extension: exts
            .into_iter()
            .map(|(ext, agg)| ExtRow {
                ext,
                agg,
                shares: shares(meta, agg.tokens, total),
            })
            .collect(),
        by_kind: kinds
            .into_iter()
            .map(|(kind, agg)| KindRow {
                kind,
                agg,
                shares: shares(meta, agg.tokens, total),
            })
            .collect(),
        by_directory: dirs
            .into_iter()
            .map(|(path, agg)| DirRow {
                path,
                depth: depth_of(path),
                agg,
                shares: shares(meta, agg.tokens, total),
            })
            .collect(),
        files: files
            .into_iter()
            .map(|file| FileRow {
                file,
                shares: shares(meta, file.tokens, total),
                tokens_per_byte: tokens_per_byte(file.tokens, file.bytes),
                over: meta.flag_over.map(|limit| file.tokens > limit),
            })
            .collect(),
        binaries,
        omitted: Omitted {
            by_extension: omitted_exts,
            by_kind: omitted_kinds,
            by_directory: omitted_dirs,
            files: omitted_files,
            binaries: omitted_binaries,
        },
        harness: meta.harness.map(|report| {
            let (items, omitted_items) = limit(harness_rows(report), meta.top);
            HarnessJson {
                name: report.name,
                startup_tokens: report.tokens(Load::Startup),
                on_demand_tokens: report.tokens(Load::OnDemand),
                excluded_files: report.excluded_files,
                rules: &report.exclusions.rules,
                unsupported_rules: &report.exclusions.unsupported,
                items,
                omitted_items,
            }
        }),
    };
    serde_json::to_string(&report).expect("report shape is always serializable")
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::count::{dir_ancestors, extension_of, BinaryRecord, Counted, FileRecord};

    fn sample() -> Aggregates {
        let mut agg = Aggregates::default();
        for (path, lines, tokens, bytes) in [
            ("b/two.rs", 2, 5, 50),
            ("a/one.md", 3, 5, 40),
            ("a/sub/åäö.rs", 20, 100, 900),
            ("Makefile", 1, 1, 9),
        ] {
            let rel = Path::new(path);
            agg.add(Counted::File {
                record: FileRecord::new(
                    path.into(),
                    extension_of(rel),
                    lines,
                    bytes,
                    bytes as usize,
                    vec![tokens],
                ),
                dirs: dir_ancestors(rel, 2),
            });
        }
        agg.add(Counted::Binary(BinaryRecord {
            path: "blob.bin".into(),
            bytes: 7,
        }));
        agg
    }

    fn meta(view: View, top: Option<usize>) -> Meta<'static> {
        Meta {
            root: Path::new("/root"),
            encoding: "enc",
            resolved: &["enc"],
            context: None,
            config: None,
            flag_over: None,
            harness: None,
            elapsed: Duration::from_millis(1230),
            depth: 2,
            view,
            top,
        }
    }

    fn preamble_text() -> String {
        format!(
            "tokcount {VERSION} · encoding enc · root /root\n\
             4 files, 26 lines, 111 tokens, ~250 tokens at 4 chars/token, 999 bytes, 1 binaries skipped, 1.23s elapsed\n"
        )
    }

    const EXT_TABLE: &str = "\
Extension  Files  Lines  Tokens     %  Bytes
.rs            2     22     105  94.6    950
.md            1      3       5   4.5     40
(none)         1      1       1   0.9      9
";

    const DIR_TABLE: &str = "\
Directory  Files  Lines  Tokens     %  Bytes
a              2     23     105  94.6    940
b              1      2       5   4.5     50
a/sub          1     20     100  90.1    900
";

    const FILE_TABLE: &str = "\
File          Lines  Tokens     %  Bytes
a/sub/åäö.rs     20     100  90.1    900
a/one.md          3       5   4.5     40
b/two.rs          2       5   4.5     50
Makefile          1       1   0.9      9
";

    #[test]
    fn text_report_is_sorted_and_aligned() {
        let expected = format!("{}\n{EXT_TABLE}\n{DIR_TABLE}", preamble_text());
        assert_eq!(text_report(&meta(View::Tables, None), &sample()), expected);
    }

    #[test]
    fn file_report_is_sorted_and_aligned() {
        let expected = format!("{}\n{FILE_TABLE}", preamble_text());
        assert_eq!(text_report(&meta(View::Files, None), &sample()), expected);
    }

    #[test]
    fn summary_report_shows_every_table() {
        let expected = format!(
            "{}\n{EXT_TABLE}\n{DIR_TABLE}\n{FILE_TABLE}",
            preamble_text()
        );
        assert_eq!(text_report(&meta(View::Summary, None), &sample()), expected);
    }

    #[test]
    fn top_limits_every_table_and_counts_the_omitted_rows() {
        let expected = format!(
            "{}
Extension  Files  Lines  Tokens     %  Bytes
.rs            2     22     105  94.6    950
+2 more rows

Directory  Files  Lines  Tokens     %  Bytes
a              2     23     105  94.6    940
+2 more rows

File          Lines  Tokens     %  Bytes
a/sub/åäö.rs     20     100  90.1    900
+3 more rows
",
            preamble_text()
        );
        assert_eq!(
            text_report(&meta(View::Summary, Some(1)), &sample()),
            expected
        );
    }

    #[test]
    fn model_name_shows_the_resolved_encoding() {
        let meta = Meta {
            encoding: "gpt-4o",
            resolved: &["o200k_base"],
            ..meta(View::Tables, None)
        };
        let report = text_report(&meta, &sample());
        assert!(
            report.contains("encoding gpt-4o (o200k_base) ·"),
            "{report}"
        );
        assert!(json_report(&meta, &sample()).contains(r#""encoding_resolved":"o200k_base""#));
    }

    #[test]
    fn markdown_report_renders_pipe_tables() {
        let expected = format!(
            "tokcount {VERSION} · encoding enc · root /root  
4 files, 26 lines, 111 tokens, ~250 tokens at 4 chars/token, 999 bytes, 1 binaries skipped, 1.23s elapsed

| File | Lines | Tokens | % | Bytes |
| --- | --: | --: | --: | --: |
| a/sub/åäö.rs | 20 | 100 | 90.1 | 900 |

+3 more rows
"
        );
        assert_eq!(
            markdown_report(&meta(View::Files, Some(1)), &sample()),
            expected
        );
    }

    #[test]
    fn tsv_report_renders_tab_separated_rows() {
        let expected = format!(
            "# tokcount {VERSION} · encoding enc · root /root
# 4 files, 26 lines, 111 tokens, ~250 tokens at 4 chars/token, 999 bytes, 1 binaries skipped, 1.23s elapsed

File\tLines\tTokens\t%\tBytes
a/sub/åäö.rs\t20\t100\t90.1\t900
# +3 more rows
"
        );
        assert_eq!(tsv_report(&meta(View::Files, Some(1)), &sample()), expected);
    }

    #[test]
    fn json_report_applies_top_and_counts_the_omitted_rows() {
        let expected = [
            r#"{"tool":"tokcount","version":""#,
            VERSION,
            r#"","root":"/root","encoding":"enc","encoding_resolved":"enc","elapsed_ms":1230,"#,
            r#""totals":{"files":4,"lines":26,"tokens":111,"share":100.0,"chars":999,"chars_estimate":250,"#,
            r#""bytes":999,"skipped_binaries":1,"skipped_errors":0},"#,
            r#""by_extension":[{"ext":".rs","files":2,"lines":22,"tokens":105,"bytes":950,"chars":950,"share":94.6}],"#,
            r#""by_kind":[],"#,
            r#""by_directory":[{"path":"a","depth":1,"files":2,"lines":23,"tokens":105,"bytes":940,"chars":940,"share":94.6}],"#,
            r#""files":[{"path":"a/sub/åäö.rs","lines":20,"tokens":100,"bytes":900,"chars":900,"share":90.1,"tokens_per_byte":0.111}],"#,
            r#""binaries":[{"path":"blob.bin","bytes":7}],"#,
            r#""omitted":{"by_extension":2,"by_kind":0,"by_directory":2,"files":3,"binaries":0}}"#,
        ]
        .concat();
        assert_eq!(
            json_report(&meta(View::Tables, Some(1)), &sample()),
            expected
        );
    }

    /// Two encodings: the second counts one token more for each file.
    fn sample_two_encodings() -> Aggregates {
        let mut agg = Aggregates::default();
        for (path, tokens) in [("a/x.rs", 10), ("y.md", 4)] {
            let rel = Path::new(path);
            agg.add(Counted::File {
                record: FileRecord::new(
                    path.into(),
                    extension_of(rel),
                    1,
                    8,
                    8,
                    vec![tokens, tokens + 1],
                ),
                dirs: dir_ancestors(rel, 1),
            });
        }
        agg
    }

    #[test]
    fn many_encodings_add_a_min_column() {
        let meta = Meta {
            encoding: "e1,e2",
            resolved: &["e1", "e2"],
            ..meta(View::Files, None)
        };
        let expected = format!(
            "tokcount {VERSION} · encoding e1,e2 (e1, e2; Tokens is the max, Min the min) · root /root
2 files, 2 lines, 14-16 tokens, ~4 tokens at 4 chars/token, 16 bytes, 0 binaries skipped, 1.23s elapsed

File    Lines  Tokens  Min     %  Bytes
a/x.rs      1      11   10  68.8      8
y.md        1       5    4  31.3      8
"
        );
        assert_eq!(text_report(&meta, &sample_two_encodings()), expected);

        let json = json_report(&meta, &sample_two_encodings());
        assert!(json.contains(r#""encoding_resolved":"e1,e2""#), "{json}");
        assert!(
            json.contains(r#""tokens":16,"tokens_min":14,"by_encoding":{"e1":14,"e2":16}"#),
            "{json}"
        );
        assert!(
            json.contains(r#"{"path":"a/x.rs","lines":1,"tokens":11,"tokens_min":10,"#),
            "{json}"
        );
    }

    #[test]
    fn context_adds_a_context_share() {
        let meta = Meta {
            context: Some(1000),
            ..meta(View::Tables, Some(1))
        };
        let report = text_report(&meta, &sample());
        assert!(
            report.contains("111 tokens, 11.1% of a 1000-token context,"),
            "{report}"
        );
        assert!(
            report.contains(
                "Tokens     %  Ctx%  Bytes\n.rs            2     22     105  94.6  10.5    950\n"
            ),
            "{report}"
        );
        let json = json_report(&meta, &sample());
        assert!(json.contains(r#""context":1000,"#), "{json}");
        assert!(
            json.contains(r#""share":94.6,"context_share":10.5}"#),
            "{json}"
        );
    }

    fn sample_kinds() -> Aggregates {
        let mut agg = Aggregates::default();
        for (path, tokens, kind) in [
            ("Cargo.lock", 300, Some("lockfile")),
            ("main.rs", 100, None),
        ] {
            let rel = Path::new(path);
            let mut record =
                FileRecord::new(path.into(), extension_of(rel), 10, 1000, 1000, vec![tokens]);
            record.kind = kind.map(String::from);
            record.kind_source = kind.map(|k| format!("builtin:{k}"));
            agg.add(Counted::File {
                record,
                dirs: vec![],
            });
        }
        agg
    }

    #[test]
    fn kinds_add_a_kind_table_and_column() {
        let meta = Meta {
            depth: 0,
            flag_over: Some(200),
            ..meta(View::Summary, None)
        };
        let report = text_report(&meta, &sample_kinds());
        let expected_tail = "\
Kind      Files  Lines  Tokens     %  Bytes
lockfile      1     10     300  75.0   1000

File        Lines  Tokens     %  Bytes      Kind  Over
Cargo.lock     10     300  75.0   1000  lockfile   yes
main.rs        10     100  25.0   1000         -     -
";
        assert!(report.ends_with(expected_tail), "{report}");
        assert!(
            report.contains("400 tokens, 1 files over 200 tokens,"),
            "{report}"
        );

        let json = json_report(&meta, &sample_kinds());
        assert!(
            json.contains(r#""by_kind":[{"kind":"lockfile","files":1,"#),
            "{json}"
        );
        assert!(
            json.contains(r#""kind":"lockfile","kind_source":"builtin:lockfile","share":75.0,"tokens_per_byte":0.3,"over":true}"#),
            "{json}"
        );
        assert!(
            json.contains(r#""tokens_per_byte":0.1,"over":false}"#),
            "{json}"
        );
    }

    #[test]
    fn no_kind_column_without_kinds() {
        let report = text_report(&meta(View::Files, None), &sample());
        assert!(!report.contains("Kind"), "{report}");
    }

    #[test]
    fn share_rounds_to_one_decimal_and_handles_zero() {
        assert_eq!(share(1, 3), 33.3);
        assert_eq!(share(2, 3), 66.7);
        assert_eq!(share(0, 0), 0.0);
    }
}
