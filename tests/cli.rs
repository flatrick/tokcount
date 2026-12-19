use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use tempfile::TempDir;

// Fixture contents, byte-identical to the files used for the golden cross-check
// against OpenAI's official Python tiktoken (uvx --with tiktoken, 2026-12-16).
const PROSE: &str = "The quick brown fox jumps over the lazy dog. Tokenization is the process of splitting text into units that a language model can process. A token is not always a word: common words may be single tokens, while rare words are split into pieces. Counting tokens accurately matters because model providers charge per token and context windows are measured in tokens.\n";
const SNIPPET_PY: &str = "def fib(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\nif __name__ == \"__main__\":\n    print(fib(10))\n";
const SNIPPET_CS: &str = "public static int Factorial(int n)\n{\n    if (n <= 1) return 1;\n    return n * Factorial(n - 1);\n}\n";

// Golden counts for the three fixtures above, from the official Python tiktoken:
//   uvx --with tiktoken python -c "import tiktoken,sys; print(len(tiktoken.get_encoding(sys.argv[1]).encode(sys.stdin.buffer.read().decode('utf-8'))))" <enc> < file
// cl100k_base: prose.txt 69 (362 bytes), snippet.py 61 (179), snippet.cs 33 (98) -> 163 tokens, 639 bytes.
// o200k_base:  prose.txt 68, snippet.py 61, snippet.cs 33 -> 162 tokens.
// gpt-4o resolves to o200k_base, so it must match the o200k numbers.

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Isolated from the user's and the system's git configuration (global gitignore).
fn bin() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tokcount"));
    cmd.env("HOME", "/nonexistent-tokcount-home")
        .env("XDG_CONFIG_HOME", "/nonexistent-tokcount-home")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_SYSTEM", "/dev/null");
    cmd
}

fn tokcount_in(dir: &Path, args: &[&str]) -> std::process::Output {
    bin()
        .args(args)
        .current_dir(dir)
        .output()
        .expect("failed to run tokcount")
}

fn json_of(out: &std::process::Output) -> Value {
    assert!(
        out.status.success(),
        "tokcount failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("tokcount emitted invalid JSON")
}

fn tokens_of(json: &Value, path: &str) -> u64 {
    json["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["path"] == path)
        .unwrap_or_else(|| panic!("file {path} missing from report"))["tokens"]
        .as_u64()
        .unwrap()
}

#[test]
fn version_help_and_list_encodings() {
    let out = bin().arg("--version").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("tokcount") && stdout.contains(VERSION),
        "{stdout}"
    );

    let out = bin().arg("--help").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    for flag in [
        "--encoding",
        "--depth",
        "--files",
        "--top",
        "--json",
        "--format",
        "--summary",
        "--no-summary",
        "--no-ignore",
        "--include-hidden",
        "--list-encodings",
    ] {
        assert!(stdout.contains(flag), "help is missing {flag}");
    }

    let out = bin().arg("--list-encodings").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.lines().any(|l| l == "cl100k_base"));
    assert!(stdout.lines().any(|l| l == "o200k_base"));
}

#[test]
fn golden_counts_match_official_tiktoken() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join("prose.txt"), PROSE).unwrap();
    std::fs::write(tmp.path().join("snippet.py"), SNIPPET_PY).unwrap();
    std::fs::write(tmp.path().join("snippet.cs"), SNIPPET_CS).unwrap();

    for (encoding, prose, total) in [
        ("cl100k_base", 69u64, 163u64),
        ("o200k_base", 68, 162),
        ("gpt-4o", 68, 162), // model name -> o200k_base
    ] {
        let out = tokcount_in(tmp.path(), &["-e", encoding, "--json"]);
        let json = json_of(&out);
        assert_eq!(json["encoding"], encoding);
        let resolved = if encoding == "gpt-4o" {
            "o200k_base"
        } else {
            encoding
        };
        assert_eq!(json["encoding_resolved"], resolved);
        assert_eq!(json["tool"], "tokcount");
        assert_eq!(json["version"], VERSION);
        assert!(json["root"].as_str().unwrap().starts_with('/'));
        assert!(json["elapsed_ms"].as_u64().is_some());
        assert_eq!(tokens_of(&json, "prose.txt"), prose);
        assert_eq!(tokens_of(&json, "snippet.py"), 61);
        assert_eq!(tokens_of(&json, "snippet.cs"), 33);
        assert_eq!(json["totals"]["files"], 3);
        assert_eq!(json["totals"]["tokens"], total);
        assert_eq!(json["totals"]["bytes"], 639);
        assert_eq!(json["totals"]["skipped_binaries"], 0);
    }
}

#[test]
fn hierarchy_rows_are_cumulative() {
    let tmp = TempDir::new().unwrap();
    std::fs::create_dir_all(tmp.path().join("a/b")).unwrap();
    std::fs::write(tmp.path().join("a/x.cs"), "class X {}\n").unwrap();
    std::fs::write(tmp.path().join("a/b/y.cs"), "class Y {}\n").unwrap();
    std::fs::write(tmp.path().join("z.md"), "# Z\n").unwrap();

    // Default depth is 1: only top-level directory rows.
    let json = json_of(&tokcount_in(tmp.path(), &["--json"]));
    let dirs = json["by_directory"].as_array().unwrap();
    assert_eq!(dirs.len(), 1, "default depth 1 should yield one row");
    assert_eq!(dirs[0]["path"], "a");
    assert_eq!(dirs[0]["depth"], 1);

    // Depth 2 adds the nested rollup; rows are subtree-cumulative.
    let json = json_of(&tokcount_in(tmp.path(), &["--depth", "2", "--json"]));
    let dirs = json["by_directory"].as_array().unwrap();
    let row = |p: &str| {
        dirs.iter()
            .find(|d| d["path"] == p)
            .unwrap_or_else(|| panic!("directory row {p} missing"))
            .clone()
    };
    let x = tokens_of(&json, "a/x.cs");
    let y = tokens_of(&json, "a/b/y.cs");
    assert_eq!(row("a")["files"], 2);
    assert_eq!(row("a")["tokens"], x + y);
    assert_eq!(row("a/b")["files"], 1);
    assert_eq!(row("a/b")["tokens"], y);
    assert_eq!(row("a/b")["depth"], 2);
    // z.md sits at the root: no directory row for it.
    assert_eq!(dirs.len(), 2);

    // Extension grouping.
    let exts = json["by_extension"].as_array().unwrap();
    let ext = |e: &str| {
        exts.iter()
            .find(|x| x["ext"] == e)
            .unwrap_or_else(|| panic!("extension row {e} missing"))
            .clone()
    };
    assert_eq!(ext(".cs")["files"], 2);
    assert_eq!(ext(".md")["files"], 1);
}

#[test]
fn dotfile_named_file_has_no_extension() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join(".gitignore"), "ignored.txt\n").unwrap();
    std::fs::write(tmp.path().join("keep.txt"), "keep\n").unwrap();

    let json = json_of(&tokcount_in(tmp.path(), &["--include-hidden", "--json"]));
    let exts = json["by_extension"].as_array().unwrap();
    let none = exts
        .iter()
        .find(|x| x["ext"] == "(none)")
        .expect("expected a (none) extension row");
    assert_eq!(none["files"], 1);
    assert_eq!(none["tokens"], tokens_of(&json, ".gitignore"));
}

#[test]
fn binary_files_are_skipped() {
    let tmp = TempDir::new().unwrap();
    let mut blob = vec![0u8; 100]; // NUL well within the 8 KiB sniff window
    blob.extend_from_slice(b"trailing text that must not be counted");
    std::fs::write(tmp.path().join("blob.bin"), blob).unwrap();
    std::fs::write(tmp.path().join("real.txt"), "hello world\n").unwrap();

    let json = json_of(&tokcount_in(tmp.path(), &["--json"]));
    assert_eq!(json["totals"]["skipped_binaries"], 1);
    assert_eq!(json["totals"]["files"], 1);
    let files = json["files"].as_array().unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(files[0]["path"], "real.txt");
}

#[test]
fn gitignore_respected_inside_a_repository() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join(".gitignore"), "ignored.txt\n").unwrap();
    std::fs::write(tmp.path().join("ignored.txt"), "bye\n").unwrap();
    std::fs::write(tmp.path().join("keep.txt"), "keep\n").unwrap();
    let status = Command::new("git")
        .args(["init", "-q"])
        .current_dir(tmp.path())
        .status()
        .expect("git available for fixture");
    assert!(status.success());

    // Default run: ignored.txt excluded, .git contents and hidden .gitignore skipped.
    let json = json_of(&tokcount_in(tmp.path(), &["--json"]));
    assert_eq!(json["totals"]["files"], 1);
    assert_eq!(json["files"][0]["path"], "keep.txt");

    // --no-ignore counts ignored.txt again (the hidden .gitignore stays skipped).
    let json = json_of(&tokcount_in(tmp.path(), &["--no-ignore", "--json"]));
    assert_eq!(json["totals"]["files"], 2);
    let paths: Vec<&str> = json["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["path"].as_str().unwrap())
        .collect();
    assert!(paths.contains(&"ignored.txt"), "{paths:?}");
    assert!(paths.contains(&"keep.txt"), "{paths:?}");
}

#[test]
fn unknown_encoding_exits_2_and_lists_encodings() {
    let tmp = TempDir::new().unwrap();
    let out = tokcount_in(tmp.path(), &["-e", "bogus_vocab"]);
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("bogus_vocab"), "{stderr}");
    assert!(stderr.contains("cl100k_base"), "{stderr}");
}

#[test]
fn missing_path_exits_1() {
    let missing: PathBuf = Path::new("/").join("nonexistent-tokcount-path");
    let out = tokcount_in(Path::new("/"), &[missing.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("tokcount:"), "{stderr}");
}

#[test]
fn text_report_renders_summary_and_tables() {
    let tmp = TempDir::new().unwrap();
    std::fs::create_dir_all(tmp.path().join("a")).unwrap();
    std::fs::write(tmp.path().join("a/x.cs"), "class X {}\n").unwrap();
    std::fs::write(tmp.path().join("z.md"), "# Z\n").unwrap();

    let out = tokcount_in(tmp.path(), &["--no-summary"]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(&format!("tokcount {VERSION}")), "{stdout}");
    assert!(stdout.contains("encoding cl100k_base"), "{stdout}");
    assert!(stdout.contains("Extension"), "{stdout}");
    assert!(stdout.contains("Directory"), "{stdout}");
    assert!(
        !stdout.contains("a/x.cs"),
        "no per-file rows without the summary"
    );

    // stdout is a pipe here, so the summary is on by default.
    let out = tokcount_in(tmp.path(), &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    for table in ["Extension", "Directory", "File "] {
        assert!(stdout.contains(table), "{stdout}");
    }
    assert!(stdout.contains("a/x.cs"), "{stdout}");

    let out = tokcount_in(tmp.path(), &["--depth", "0"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!stdout.contains("Directory"), "{stdout}");

    let out = tokcount_in(tmp.path(), &["--files", "--top", "1"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("File"), "{stdout}");
    let file_rows = stdout
        .lines()
        .filter(|l| l.contains("a/x.cs") || l.contains("z.md"))
        .count();
    assert_eq!(file_rows, 1, "--top 1 should keep one file row");
}
#[cfg(unix)]
#[test]
fn unreadable_paths_are_reported_and_the_scan_continues() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new().unwrap();
    let locked_dir = tmp.path().join("locked");
    let locked_file = tmp.path().join("locked.txt");
    std::fs::create_dir(&locked_dir).unwrap();
    std::fs::write(&locked_file, "secret\n").unwrap();
    std::fs::write(tmp.path().join("keep.txt"), "keep\n").unwrap();
    let set_mode = |path: &Path, mode| {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap()
    };
    set_mode(&locked_dir, 0o000);
    set_mode(&locked_file, 0o000);
    if std::fs::read_dir(&locked_dir).is_ok() {
        return; // root ignores file modes
    }

    let json_out = tokcount_in(tmp.path(), &["--json"]);
    let text_out = tokcount_in(tmp.path(), &[]);
    set_mode(&locked_dir, 0o755);

    assert_eq!(json_out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&json_out.stderr);
    assert_eq!(stderr.lines().count(), 2, "{stderr}");
    assert!(
        stderr.lines().all(|l| l.starts_with("tokcount: ")),
        "{stderr}"
    );
    assert!(stderr.contains("locked.txt"), "{stderr}");
    let json: Value = serde_json::from_slice(&json_out.stdout).expect("report still emitted");
    assert_eq!(json["totals"]["files"], 1);
    assert_eq!(json["totals"]["skipped_errors"], 2);
    assert_eq!(json["files"][0]["path"], "keep.txt");

    assert_eq!(text_out.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&text_out.stdout);
    assert!(stdout.contains("2 unreadable"), "{stdout}");
}

#[test]
fn closed_stdout_is_not_an_error() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join("keep.txt"), "keep\n").unwrap();

    for args in [&["--json"][..], &[], &["--list-encodings"]] {
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let out = bin()
            .args(args)
            .current_dir(tmp.path())
            .stdout(writer)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
        assert!(stderr.is_empty(), "{args:?}: {stderr}");
    }
}

#[test]
fn git_directories_are_skipped_only_below_the_root() {
    let tmp = TempDir::new().unwrap();
    let hooks = tmp.path().join(".git/hooks");
    std::fs::create_dir_all(&hooks).unwrap();
    std::fs::write(hooks.join("hook.txt"), "hook\n").unwrap();
    std::fs::write(tmp.path().join("keep.txt"), "keep\n").unwrap();

    let json = json_of(&tokcount_in(tmp.path(), &["--include-hidden", "--json"]));
    assert_eq!(json["totals"]["files"], 1);
    assert_eq!(json["files"][0]["path"], "keep.txt");

    for (root, file) in [(".git/hooks", "hook.txt"), (".git", "hooks/hook.txt")] {
        let json = json_of(&tokcount_in(tmp.path(), &[root, "--json"]));
        assert_eq!(json["totals"]["files"], 1, "root {root}");
        assert_eq!(json["files"][0]["path"], file);
    }
}

#[test]
fn no_ignore_disables_every_ignore_source() {
    let tmp = TempDir::new().unwrap();
    std::fs::create_dir_all(tmp.path().join(".git/info")).unwrap();
    std::fs::write(tmp.path().join(".git/info/exclude"), "excluded.txt\n").unwrap();
    std::fs::write(tmp.path().join(".ignore"), "dot-ignored.txt\n").unwrap();
    let config = tmp.path().join(".gitconfig");
    let global = tmp.path().join(".global-ignore");
    std::fs::write(&global, "global.txt\n").unwrap();
    std::fs::write(
        &config,
        format!("[core]\nexcludesFile = {}\n", global.display()),
    )
    .unwrap();
    for name in ["excluded.txt", "dot-ignored.txt", "global.txt", "keep.txt"] {
        std::fs::write(tmp.path().join(name), "text\n").unwrap();
    }
    let files = |args: &[&str]| {
        let out = bin()
            .env("GIT_CONFIG_GLOBAL", &config)
            .args(args)
            .current_dir(tmp.path())
            .output()
            .unwrap();
        json_of(&out)["totals"]["files"].as_u64().unwrap()
    };

    assert_eq!(files(&["--json"]), 1);
    assert_eq!(files(&["--no-ignore", "--json"]), 4);
}

#[test]
fn depth_limits_the_files_only_with_the_files_flag() {
    let tmp = TempDir::new().unwrap();
    std::fs::create_dir_all(tmp.path().join("a/b")).unwrap();
    for name in ["root.txt", "a/one.txt", "a/b/two.txt"] {
        std::fs::write(tmp.path().join(name), "text\n").unwrap();
    }
    // (total files, files in each directory row)
    let counts = |args: &[&str]| {
        let json = json_of(&tokcount_in(tmp.path(), &[args, &["--json"]].concat()));
        let dirs: Vec<u64> = json["by_directory"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d["files"].as_u64().unwrap())
            .collect();
        (json["totals"]["files"].as_u64().unwrap(), dirs)
    };

    // Without --files: every file counts; --depth selects the directory rows.
    assert_eq!(counts(&[]), (3, vec![2]));
    assert_eq!(counts(&["--depth", "0"]), (3, vec![]));
    assert_eq!(counts(&["--depth", "1"]), (3, vec![2]));
    assert_eq!(counts(&["--depth", "2"]), (3, vec![2, 1]));

    // With --files: only the files visible at that depth count.
    assert_eq!(counts(&["--files"]), (3, vec![2]));
    assert_eq!(counts(&["--files", "--depth", "0"]), (1, vec![]));
    assert_eq!(counts(&["--files", "--depth", "1"]), (2, vec![1]));
    assert_eq!(counts(&["--files", "--depth", "2"]), (3, vec![2, 1]));
}

#[test]
fn files_prints_only_the_file_table() {
    let tmp = TempDir::new().unwrap();
    std::fs::create_dir(tmp.path().join("a")).unwrap();
    std::fs::write(tmp.path().join("root.txt"), "text\n").unwrap();
    std::fs::write(tmp.path().join("a/one.txt"), "text\n").unwrap();

    let out = tokcount_in(tmp.path(), &["--depth", "0", "--files"]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("root.txt"), "{stdout}");
    for absent in ["one.txt", "Extension", "Directory"] {
        assert!(!stdout.contains(absent), "{stdout}");
    }
}

#[test]
fn summary_top_applies_to_json_and_counts_the_omitted_rows() {
    let tmp = TempDir::new().unwrap();
    for i in 0..12 {
        std::fs::write(
            tmp.path().join(format!("f{i:02}.txt")),
            "word ".repeat(i + 1),
        )
        .unwrap();
    }

    let json = json_of(&tokcount_in(tmp.path(), &["--json"]));
    assert_eq!(json["files"].as_array().unwrap().len(), 10);
    assert_eq!(json["files"][0]["path"], "f11.txt");
    assert_eq!(json["omitted"]["files"], 2);
    assert_eq!(json["totals"]["files"], 12);

    let json = json_of(&tokcount_in(tmp.path(), &["--json", "--no-summary"]));
    assert_eq!(json["files"].as_array().unwrap().len(), 12);
    assert_eq!(json["omitted"]["files"], 0);

    let json = json_of(&tokcount_in(tmp.path(), &["--json", "--top", "3"]));
    assert_eq!(json["files"].as_array().unwrap().len(), 3);
    assert_eq!(json["omitted"]["files"], 9);
}

#[test]
fn format_selects_markdown_and_tsv() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join("keep.txt"), "keep\n").unwrap();

    let out = tokcount_in(tmp.path(), &["--format", "md"]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("| File | Lines | Tokens | % | Bytes |"),
        "{stdout}"
    );
    assert!(stdout.contains("| keep.txt | 1 |"), "{stdout}");

    let out = tokcount_in(tmp.path(), &["--format", "tsv"]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.starts_with("# tokcount"), "{stdout}");
    assert!(stdout.contains("keep.txt\t1\t"), "{stdout}");

    let json = json_of(&tokcount_in(tmp.path(), &["--format", "json"]));
    assert_eq!(json["files"][0]["share"], 100.0);
}

#[test]
fn many_encodings_report_the_max_and_min_of_the_single_counts() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join("prose.txt"), PROSE).unwrap();
    std::fs::write(tmp.path().join("snippet.py"), SNIPPET_PY).unwrap();

    let total = |enc: &str| {
        json_of(&tokcount_in(tmp.path(), &["-e", enc, "--json"]))["totals"]["tokens"]
            .as_u64()
            .unwrap()
    };
    let singles: Vec<u64> = ["cl100k_base", "o200k_base", "llama3", "qwen2"]
        .iter()
        .map(|e| total(e))
        .collect();

    let json = json_of(&tokcount_in(tmp.path(), &["-e", "generic", "--json"]));
    assert_eq!(
        json["encoding_resolved"],
        "cl100k_base,o200k_base,llama3,qwen2"
    );
    assert_eq!(json["totals"]["tokens"], *singles.iter().max().unwrap());
    assert_eq!(json["totals"]["tokens_min"], *singles.iter().min().unwrap());
    assert_eq!(json["totals"]["by_encoding"]["llama3"], singles[2]);
    assert_eq!(
        json["totals"]["chars_estimate"],
        (PROSE.len() + SNIPPET_PY.len()).div_ceil(4)
    );

    let out = tokcount_in(tmp.path(), &["-e", "cl100k_base,bogus_vocab"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("'bogus_vocab'"));
}

#[test]
fn context_reports_the_share_of_a_context_window() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join("prose.txt"), PROSE).unwrap();

    let json = json_of(&tokcount_in(tmp.path(), &["--context", "690", "--json"]));
    assert_eq!(json["context"], 690);
    assert_eq!(json["totals"]["context_share"], 10.0); // 69 of 690
    assert_eq!(json["files"][0]["context_share"], 10.0);

    let out = tokcount_in(tmp.path(), &["--context", "0"]);
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn config_file_sets_defaults_that_the_cli_overrides() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join("prose.txt"), PROSE).unwrap();
    let config = tmp.path().join(".tokcount.toml");
    std::fs::write(
        &config,
        "encoding = \"o200k_base\"\nformat = \"json\"\ncontext = 690\n",
    )
    .unwrap();

    let json = json_of(&tokcount_in(tmp.path(), &[]));
    assert_eq!(json["encoding"], "o200k_base");
    assert_eq!(json["totals"]["tokens"], 68);
    assert_eq!(json["context"], 690);
    assert_eq!(
        json["config"],
        config.canonicalize().unwrap().to_str().unwrap()
    );
    // The hidden config file is not counted.
    assert_eq!(json["totals"]["files"], 1);

    let json = json_of(&tokcount_in(tmp.path(), &["-e", "cl100k_base"]));
    assert_eq!(json["totals"]["tokens"], 69);

    let out = tokcount_in(tmp.path(), &["--format", "text"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(" · config /"), "{stdout}");

    let out = tokcount_in(tmp.path(), &["--no-config"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.starts_with("tokcount "), "{stdout}");
    assert!(!stdout.contains("config"), "{stdout}");
}

#[test]
fn config_flag_selects_a_file_and_errors_exit_2() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join("prose.txt"), PROSE).unwrap();
    let elsewhere = TempDir::new().unwrap();
    let other = elsewhere.path().join("other.toml");
    std::fs::write(&other, "encoding = \"o200k_base\"\n").unwrap();

    let json = json_of(&tokcount_in(
        tmp.path(),
        &["--config", other.to_str().unwrap(), "--json"],
    ));
    assert_eq!(json["totals"]["tokens"], 68);

    std::fs::write(tmp.path().join(".tokcount.toml"), "tpo = 5\n").unwrap();
    let out = tokcount_in(tmp.path(), &["--json"]);
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("tpo") && stderr.contains(".tokcount.toml"),
        "{stderr}"
    );

    std::fs::write(tmp.path().join(".tokcount.toml"), "context = 0\n").unwrap();
    assert_eq!(tokcount_in(tmp.path(), &[]).status.code(), Some(2));

    let missing = tmp.path().join("missing.toml");
    let out = tokcount_in(tmp.path(), &["--config", missing.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn config_is_found_up_to_the_repository_root() {
    let tmp = TempDir::new().unwrap();
    let sub = tmp.path().join("a");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::create_dir(tmp.path().join(".git")).unwrap();
    std::fs::write(sub.join("prose.txt"), PROSE).unwrap();
    std::fs::write(
        tmp.path().join(".tokcount.toml"),
        "encoding = \"o200k_base\"\n",
    )
    .unwrap();

    let json = json_of(&tokcount_in(&sub, &["--json"]));
    assert_eq!(json["totals"]["tokens"], 68);
}

#[test]
fn kinds_come_from_builtin_config_and_cli_rules() {
    let tmp = TempDir::new().unwrap();
    std::fs::create_dir_all(tmp.path().join("vendor/lib")).unwrap();
    std::fs::write(tmp.path().join("Cargo.lock"), "lock\n").unwrap();
    std::fs::write(tmp.path().join("vendor/lib/a.js"), "x\n").unwrap();
    std::fs::write(tmp.path().join("gen.rs"), "// @generated\nfn f() {}\n").unwrap();
    std::fs::write(tmp.path().join("main.rs"), "fn main() {}\n").unwrap();
    std::fs::write(
        tmp.path().join(".tokcount.toml"),
        "[[kind]]\nglob = \"vendor/**\"\nkind = \"vendored\"\n",
    )
    .unwrap();

    let kinds = |args: &[&str]| {
        let json = json_of(&tokcount_in(tmp.path(), &[args, &["--json"]].concat()));
        json["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| {
                (
                    f["path"].as_str().unwrap().to_string(),
                    f["kind"].as_str().map(String::from),
                    f["kind_source"].as_str().map(String::from),
                )
            })
            .collect::<Vec<_>>()
    };
    let find = |all: &[(String, Option<String>, Option<String>)], path: &str| {
        let row = all.iter().find(|r| r.0 == path).unwrap();
        (row.1.clone(), row.2.clone())
    };
    let s = |v: &str| Some(v.to_string());

    let all = kinds(&[]);
    assert_eq!(
        find(&all, "Cargo.lock"),
        (s("lockfile"), s("builtin:lockfile"))
    );
    assert_eq!(
        find(&all, "gen.rs"),
        (s("generated"), s("builtin:generated"))
    );
    assert_eq!(
        find(&all, "vendor/lib/a.js"),
        (s("vendored"), s("config:1"))
    );
    assert_eq!(find(&all, "main.rs"), (None, None));

    // A CLI rule wins over config and built-in rules; `none` removes a kind.
    let all = kinds(&[
        "--kind",
        "vendor/**=third-party",
        "--kind",
        "Cargo.lock=none",
    ]);
    assert_eq!(
        find(&all, "vendor/lib/a.js"),
        (s("third-party"), s("cli:1"))
    );
    assert_eq!(find(&all, "Cargo.lock"), (None, None));

    let out = tokcount_in(tmp.path(), &["--kind", "no-equals-sign"]);
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("GLOB=KIND"), "{stderr}");
}

#[test]
fn config_thresholds_and_flag_over() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join("small.json"), "[1, 2, 3]\n").unwrap();
    std::fs::write(tmp.path().join("prose.txt"), PROSE).unwrap();

    let json = json_of(&tokcount_in(tmp.path(), &["--json", "--flag-over", "50"]));
    assert!(json["files"][1].get("kind").is_none(), "{json}");
    assert_eq!(json["files"][0]["path"], "prose.txt");
    assert_eq!(json["files"][0]["over"], true);
    assert_eq!(json["files"][1]["over"], false);

    std::fs::write(
        tmp.path().join(".tokcount.toml"),
        "data_min_bytes = 5\nflag_over = 100\n",
    )
    .unwrap();
    let json = json_of(&tokcount_in(tmp.path(), &["--json"]));
    let small = json["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["path"] == "small.json")
        .unwrap();
    assert_eq!(small["kind"], "data");
    assert_eq!(json["files"][0]["over"], false);
    assert_eq!(json["by_kind"][0]["kind"], "data");
}

#[test]
fn claude_harness_hides_denied_files_and_reports_loaded_files() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    std::fs::create_dir_all(root.join(".claude")).unwrap();
    std::fs::create_dir_all(root.join("secrets")).unwrap();
    std::fs::write(
        root.join(".claude/settings.json"),
        r#"{"permissions":{"deny":["Read(./secrets/**)","Read(//etc/**)"]}}"#,
    )
    .unwrap();
    std::fs::write(root.join("secrets/key.txt"), "secret\n").unwrap();
    std::fs::write(root.join("CLAUDE.md"), PROSE).unwrap();
    std::fs::write(root.join("main.rs"), "fn main() {}\n").unwrap();

    let without = json_of(&tokcount_in(root, &["--json"]));
    assert_eq!(without["totals"]["files"], 3);
    assert!(without.get("harness").is_none());

    let json = json_of(&tokcount_in(root, &["--json", "--harness", "claude"]));
    assert_eq!(json["totals"]["files"], 2, "secrets/key.txt is hidden");
    let h = &json["harness"];
    assert_eq!(h["name"], "claude");
    assert_eq!(h["excluded_files"], 1);
    assert_eq!(h["startup_tokens"], 69); // PROSE in cl100k_base
    assert_eq!(h["items"][0]["path"], "CLAUDE.md");
    assert_eq!(h["items"][0]["load"], "startup");
    assert_eq!(h["unsupported_rules"].as_array().unwrap().len(), 1);

    let out = tokcount_in(root, &["--harness", "claude", "--format", "text"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("harness claude: 69 tokens at startup, 0 on demand, 1 files hidden by deny rules, 1 deny rules not applied"),
        "{stdout}"
    );
    assert!(stdout.contains("Harness file"), "{stdout}");

    std::fs::write(root.join(".tokcount.toml"), "harness = \"claude\"\n").unwrap();
    let json = json_of(&tokcount_in(root, &["--json"]));
    assert_eq!(json["harness"]["name"], "claude");

    std::fs::write(root.join(".tokcount.toml"), "harness = \"nope\"\n").unwrap();
    assert_eq!(tokcount_in(root, &[]).status.code(), Some(2));
    let out = tokcount_in(root, &["--no-config", "--harness", "nope"]);
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn ignore_file_applies_extra_ignore_files() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join(".cursorignore"), "big.txt\n").unwrap();
    std::fs::write(tmp.path().join(".aiderignore"), "keep.txt\n").unwrap();
    std::fs::write(tmp.path().join("big.txt"), "big\n").unwrap();
    std::fs::write(tmp.path().join("keep.txt"), "keep\n").unwrap();
    let files = |args: &[&str]| {
        json_of(&tokcount_in(tmp.path(), &[args, &["--json"]].concat()))["totals"]["files"]
            .as_u64()
            .unwrap()
    };

    assert_eq!(files(&[]), 2);
    assert_eq!(files(&["--ignore-file", ".cursorignore"]), 1);
    assert_eq!(
        files(&[
            "--ignore-file",
            ".cursorignore",
            "--ignore-file",
            ".aiderignore"
        ]),
        0
    );
    assert_eq!(files(&["--ignore-file", ".cursorignore", "--no-ignore"]), 2);

    std::fs::write(
        tmp.path().join(".tokcount.toml"),
        "ignore_files = [\".cursorignore\"]\n",
    )
    .unwrap();
    assert_eq!(files(&[]), 1);
    // CLI names add to the names in the file.
    assert_eq!(files(&["--ignore-file", ".aiderignore"]), 0);
}

#[test]
fn json_lists_skipped_binaries_largest_first() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join("small.bin"), [0u8; 10]).unwrap();
    std::fs::write(tmp.path().join("large.bin"), [0u8; 500]).unwrap();
    std::fs::write(tmp.path().join("real.txt"), "hello\n").unwrap();

    let json = json_of(&tokcount_in(tmp.path(), &["--json"]));
    assert_eq!(json["totals"]["skipped_binaries"], 2);
    assert_eq!(json["binaries"][0]["path"], "large.bin");
    assert_eq!(json["binaries"][0]["bytes"], 500);
    assert_eq!(json["binaries"][1]["path"], "small.bin");

    let json = json_of(&tokcount_in(tmp.path(), &["--json", "--top", "1"]));
    assert_eq!(json["binaries"].as_array().unwrap().len(), 1);
    assert_eq!(json["omitted"]["binaries"], 1);
}
