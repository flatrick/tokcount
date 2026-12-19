mod classify;
mod config;
mod count;
mod harness;
mod report;
mod walk;

use std::io::{self, ErrorKind, IsTerminal, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{bail, Context, Error, Result};
use clap::Parser;

use report::{Format, View};

#[derive(Parser)]
#[command(
    version,
    about = "tokei for tokens: real BPE token counts per directory, extension, and file"
)]
struct Cli {
    /// Directory to scan (default: current directory)
    path: Option<PathBuf>,

    /// Encoding or model name (e.g. cl100k_base, gpt-4o), a comma list, `generic`, or `all`.
    /// With more than one encoding, Tokens is the largest count and Min the smallest [default: cl100k_base]
    #[arg(short, long, value_name = "NAME")]
    encoding: Option<String>,

    /// Show each row as a percent of an N-token context window
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u64).range(1..))]
    context: Option<u64>,

    /// Show N directory levels; each directory row sums its full subtree [default: 1].
    /// With --files: count and show only the files at most N levels below PATH [default: all]
    #[arg(long, value_name = "N")]
    depth: Option<usize>,

    /// Show a per-file table instead of the extension and directory tables
    #[arg(long)]
    files: bool,

    /// Show the extension, directory, and file tables, each limited to --top rows [default: on when stdout is not a terminal]
    #[arg(long, overrides_with = "no_summary")]
    summary: bool,

    /// Turn off --summary
    #[arg(long)]
    no_summary: bool,

    /// Limit each table and JSON array to its N largest rows by tokens [default: 10 with --summary]
    #[arg(long, value_name = "N")]
    top: Option<usize>,

    /// Output format [default: text]
    #[arg(long, value_enum)]
    format: Option<Format>,

    /// Same as --format json
    #[arg(long)]
    json: bool,

    /// Count files that .gitignore, .ignore, or other git exclude rules would exclude
    #[arg(long)]
    no_ignore: bool,

    /// Also apply ignore files with this name (gitignore syntax), for example .cursorignore.
    /// Repeatable. --no-ignore turns them off too
    #[arg(long, value_name = "NAME")]
    ignore_file: Vec<String>,

    /// Count hidden files and directories
    #[arg(long)]
    include_hidden: bool,

    /// Give files that match GLOB the kind KIND; `none` removes the kind. Repeatable.
    /// A glob without `/` matches the file name at any depth
    #[arg(long, value_name = "GLOB=KIND")]
    kind: Vec<String>,

    /// Mark each file with more than N tokens
    #[arg(long, value_name = "N")]
    flag_over: Option<usize>,

    /// Apply the rules of an agent harness: skip the files that it hides, and report the
    /// files that it loads by itself
    #[arg(long, value_name = "NAME", value_parser = clap::builder::PossibleValuesParser::new(harness::NAMES))]
    harness: Option<String>,

    /// Read settings from this file, not from the nearest .tokcount.toml
    #[arg(long, value_name = "PATH", conflicts_with = "no_config")]
    config: Option<PathBuf>,

    /// Do not read a .tokcount.toml file
    #[arg(long)]
    no_config: bool,

    /// List available encodings and exit
    #[arg(long)]
    list_encodings: bool,
}

/// Usage error: print it and exit 2.
fn usage(err: &Error) -> ExitCode {
    warn(err);
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let tty = io::stdout().is_terminal();
    match run(&Cli::parse(), tty, &mut io::stdout().lock()) {
        Ok(code) => code,
        Err(err) => {
            warn(&err);
            ExitCode::FAILURE
        }
    }
}

fn run(cli: &Cli, tty: bool, out: &mut impl Write) -> Result<ExitCode> {
    if cli.list_encodings {
        let names: String = tiktoken::list_encodings()
            .iter()
            .map(|name| format!("{name}\n"))
            .collect();
        emit(out, &names)?;
        return Ok(ExitCode::SUCCESS);
    }

    let requested = cli.path.clone().unwrap_or_else(|| PathBuf::from("."));
    let root = requested
        .canonicalize()
        .with_context(|| format!("cannot access {}", requested.display()))?;
    if !root.is_dir() {
        bail!("{}: not a directory", root.display());
    }

    let config_path = match (&cli.config, cli.no_config) {
        (Some(path), _) => Some(path.clone()),
        (None, true) => None,
        (None, false) => config::find(&root),
    };
    let cfg: config::Config = match config_path.as_deref().map(config::load).transpose() {
        Ok(cfg) => cfg.unwrap_or_default(),
        Err(err) => return Ok(usage(&err)),
    };
    if cfg.context == Some(0) {
        return Ok(usage(&anyhow::anyhow!("context must be 1 or more")));
    }

    let classifier = match build_classifier(&cli.kind, &cfg) {
        Ok(classifier) => classifier,
        Err(err) => return Ok(usage(&err)),
    };
    let flag_over = cli.flag_over.or(cfg.flag_over);
    let harness = match cli.harness.as_ref().or(cfg.harness.as_ref()) {
        None => None,
        Some(name) => match harness::by_name(name) {
            Some(h) => Some(h),
            None => {
                return Ok(usage(&anyhow::anyhow!(
                    "unknown harness '{name}' (known: {})",
                    harness::NAMES.join(", ")
                )))
            }
        },
    };

    let encoding = cli
        .encoding
        .clone()
        .or(cfg.encoding)
        .unwrap_or_else(|| "cl100k_base".to_string());
    let context = cli.context.or(cfg.context);
    let depth = cli.depth.or(cfg.depth);
    let files = cli.files || cfg.files == Some(true);
    let no_ignore = cli.no_ignore || cfg.no_ignore == Some(true);
    let include_hidden = cli.include_hidden || cfg.include_hidden == Some(true);
    // CLI names add to the names in the config file.
    let mut ignore_files = cfg.ignore_files.clone().unwrap_or_default();
    ignore_files.extend(cli.ignore_file.iter().cloned());
    let summary_setting = match (cli.summary, cli.no_summary) {
        (true, _) => Some(true),
        (false, true) => Some(false),
        (false, false) => cfg.summary,
    };
    let format = if cli.json {
        Format::Json
    } else {
        cli.format.or(cfg.format).unwrap_or(Format::Text)
    };

    let resolved = match resolve_encodings(&encoding) {
        Ok(names) => names,
        Err(unknown) => {
            eprintln!("tokcount: unknown encoding or model '{unknown}'");
            eprintln!("available encodings (or `generic`, `all`):");
            for name in tiktoken::list_encodings() {
                eprintln!("  {name}");
            }
            return Ok(ExitCode::from(2));
        }
    };
    let encodings: Vec<_> = resolved
        .iter()
        .map(|name| tiktoken::get_encoding(name).expect("resolved names are embedded encodings"))
        .collect();

    let walked = walk::walk(&walk::Options {
        root: &root,
        no_ignore,
        include_hidden,
        ignore_files: &ignore_files,
        depth: depth.filter(|_| files),
    });
    let dir_depth = depth.unwrap_or(1);
    let mut walked = walked;
    let mut harness_report = None;
    if let Some(h) = &harness {
        let exclusions = h.exclusions(&root)?;
        let before = walked.entries.len();
        walked.entries.retain(|e| !exclusions.excludes(&e.rel));
        harness_report = Some(harness::Report {
            name: h.name(),
            items: Vec::new(),
            excluded_files: before - walked.entries.len(),
            exclusions,
        });
    }

    let start = Instant::now();
    let mut agg = count::count_all(&walked.entries, &encodings, &classifier, dir_depth);
    if let (Some(h), Some(report)) = (&harness, &mut harness_report) {
        let count = |text: &str| encodings.iter().map(|e| e.count(text)).max().unwrap_or(0);
        report.items = h.context(&root, &count);
    }
    let elapsed = start.elapsed();
    agg.errors.extend(walked.errors);

    for err in &agg.errors {
        warn(err);
    }

    let summary = !files && summary_setting.unwrap_or(!tty);
    let view = match (files, summary) {
        (true, _) => View::Files,
        (false, true) => View::Summary,
        (false, false) => View::Tables,
    };
    let meta = report::Meta {
        root: &root,
        encoding: &encoding,
        resolved: &resolved,
        context,
        config: config_path.as_deref(),
        flag_over,
        harness: harness_report.as_ref(),
        elapsed,
        depth: dir_depth,
        view,
        top: cli.top.or(cfg.top).or(summary.then_some(10)),
    };

    let report = match format {
        Format::Text => report::text_report(&meta, &agg),
        Format::Md => report::markdown_report(&meta, &agg),
        Format::Tsv => report::tsv_report(&meta, &agg),
        Format::Json => report::json_report(&meta, &agg) + "\n",
    };
    emit(out, &report)?;
    Ok(if agg.errors.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

/// CLI rules first, then config rules in file order.
fn build_classifier(cli_rules: &[String], cfg: &config::Config) -> Result<classify::Classifier> {
    let mut rules = Vec::new();
    for (i, value) in cli_rules.iter().enumerate() {
        rules.push(classify::Rule::parse_cli(value, i + 1)?);
    }
    for (i, rule) in cfg.kind.iter().enumerate() {
        rules.push(classify::Rule::new(
            &rule.glob,
            &rule.kind,
            format!("config:{}", i + 1),
        )?);
    }
    let defaults = classify::Classifier::default();
    Ok(classify::Classifier {
        rules,
        minified_line_length: cfg
            .minified_line_length
            .unwrap_or(defaults.minified_line_length),
        data_min_bytes: cfg.data_min_bytes.unwrap_or(defaults.data_min_bytes),
    })
}

/// Encodings in the `generic` set: one for each tokenizer family.
const GENERIC: [&str; 4] = ["cl100k_base", "o200k_base", "llama3", "qwen2"];

/// Resolve an `--encoding` value to embedded encoding names, without duplicates.
/// Returns the first unknown item as the error.
fn resolve_encodings(spec: &str) -> Result<Vec<&'static str>, String> {
    let mut names = Vec::new();
    for item in spec.split(',').map(str::trim) {
        let found: Vec<&'static str> = match item {
            "generic" => GENERIC.to_vec(),
            "all" => tiktoken::list_encodings().to_vec(),
            _ => {
                let name = tiktoken::list_encodings()
                    .iter()
                    .copied()
                    .find(|&n| n == item)
                    .or_else(|| tiktoken::model_to_encoding(item))
                    .filter(|&n| tiktoken::get_encoding(n).is_some())
                    .ok_or_else(|| item.to_string())?;
                vec![name]
            }
        };
        for name in found {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    Ok(names)
}

/// Write `text` to `out`. A closed pipe (`tokcount | head`) is a normal end, not an error.
fn emit(out: &mut impl Write, text: &str) -> Result<()> {
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Err(err) if err.kind() != ErrorKind::BrokenPipe => Err(err).context("writing output"),
        _ => Ok(()),
    }
}

/// Unlike `eprintln!`, this does not panic when stderr is closed.
fn warn(err: &Error) {
    let _ = writeln!(io::stderr(), "tokcount: {err:#}");
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FailingWriter(ErrorKind);

    impl Write for FailingWriter {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(self.0.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn resolve_encodings_expands_sets_and_removes_duplicates() {
        assert_eq!(resolve_encodings("gpt-4o"), Ok(vec!["o200k_base"]));
        assert_eq!(
            resolve_encodings("o200k_base,gpt-4o, llama3"),
            Ok(vec!["o200k_base", "llama3"])
        );
        assert_eq!(resolve_encodings("generic"), Ok(GENERIC.to_vec()));
        assert_eq!(
            resolve_encodings("all").unwrap().len(),
            tiktoken::list_encodings().len()
        );
        assert_eq!(resolve_encodings("cl100k_base,bogus"), Err("bogus".into()));
    }

    #[test]
    fn emit_ignores_only_a_closed_pipe() {
        assert!(emit(&mut FailingWriter(ErrorKind::BrokenPipe), "x").is_ok());
        assert!(emit(&mut FailingWriter(ErrorKind::StorageFull), "x").is_err());
    }
}
