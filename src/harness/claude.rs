//! Claude Code. The rules follow the Claude Code documentation (read 2026-12-19):
//! <https://code.claude.com/docs/en/memory>, `/skills`, `/sub-agents`, `/permissions`.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use ignore::WalkBuilder;

use super::{display_path, repo_root, Exclusions, Harness, Item, Load};

pub struct Claude;

/// Instruction files that load at startup, in each directory from the repository root down.
const INSTRUCTION_FILES: &[&str] = &["CLAUDE.md", ".claude/CLAUDE.md", "CLAUDE.local.md"];
/// Read only when no instruction file exists.
const FALLBACK_FILE: &str = "AGENTS.md";
const SETTINGS_FILES: &[&str] = &[".claude/settings.json", ".claude/settings.local.json"];
/// "a maximum depth of four hops"
const MAX_IMPORT_DEPTH: usize = 4;
/// The skill listing truncates `description` plus `when_to_use` at this many characters.
const SKILL_LISTING_CHARS: usize = 1536;

impl Harness for Claude {
    fn name(&self) -> &'static str {
        "claude"
    }

    /// `Read(...)` deny rules in the project settings. They use gitignore syntax.
    /// `./p` is relative to the working directory, which is the scan root here.
    fn exclusions(&self, root: &Path) -> Result<Exclusions> {
        let mut rules = Vec::new();
        let mut unsupported = Vec::new();
        for file in SETTINGS_FILES {
            let path = root.join(file);
            let Ok(text) = fs::read_to_string(&path) else {
                continue;
            };
            let json: serde_json::Value = serde_json::from_str(&text)
                .map_err(|err| anyhow::anyhow!("parsing {}: {err}", path.display()))?;
            let deny = json["permissions"]["deny"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            for rule in deny.iter().filter_map(|r| r.as_str()) {
                let Some(pattern) = rule.strip_prefix("Read(").and_then(|r| r.strip_suffix(')'))
                else {
                    continue;
                };
                match to_gitignore(pattern) {
                    Some(line) => rules.push((line, format!("{file}: {rule}"))),
                    None => unsupported.push(format!(
                        "{file}: {rule} (only ./path and plain patterns are applied)"
                    )),
                }
            }
        }
        Exclusions::new(root, rules, unsupported)
    }

    fn context(&self, root: &Path, count: &dyn Fn(&str) -> usize) -> Vec<Item> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let top = repo_root(root).unwrap_or_else(|| root.to_path_buf());
        // Highest directory first, down to the working directory.
        let mut dirs: Vec<&Path> = root
            .ancestors()
            .take_while(|dir| dir.starts_with(&top))
            .collect();
        dirs.reverse();

        let mut instructions: Vec<PathBuf> = dirs
            .iter()
            .flat_map(|dir| INSTRUCTION_FILES.iter().map(move |f| dir.join(f)))
            .filter(|p| p.is_file())
            .collect();
        if instructions.is_empty() {
            instructions = dirs
                .iter()
                .map(|dir| dir.join(FALLBACK_FILE))
                .filter(|p| p.is_file())
                .collect();
        }
        for path in instructions {
            add_markdown(
                &mut out,
                &mut seen,
                root,
                &path,
                "instructions",
                Load::Startup,
                count,
            );
        }

        for path in markdown_files(&root.join(".claude/rules")) {
            let text = read(&path);
            let scoped = frontmatter(&text).is_some_and(|f| f.has("paths"));
            let (part, load) = if scoped {
                ("path-scoped rule", Load::OnDemand)
            } else {
                ("rule", Load::Startup)
            };
            add_markdown(&mut out, &mut seen, root, &path, part, load, count);
        }

        for path in subdirectory_instructions(root) {
            add_markdown(
                &mut out,
                &mut seen,
                root,
                &path,
                "subdirectory instructions",
                Load::OnDemand,
                count,
            );
        }

        for path in skill_files(&root.join(".claude/skills")) {
            let text = read(&path);
            let front = frontmatter(&text).unwrap_or_default();
            if !front
                .value("disable-model-invocation")
                .is_some_and(|v| v == "true")
            {
                let mut listing = front.value("description").unwrap_or_default();
                if let Some(when) = front.value("when_to_use") {
                    listing = format!("{listing} {when}");
                }
                let listing: String = listing.chars().take(SKILL_LISTING_CHARS).collect();
                let name = front.value("name").unwrap_or_default();
                out.push(item(
                    root,
                    &path,
                    "skill description",
                    Load::Startup,
                    count(&format!("{name}: {listing}")),
                ));
            }
            out.push(item(
                root,
                &path,
                "skill body",
                Load::OnDemand,
                count(body(&text)),
            ));
        }

        for path in markdown_files(&root.join(".claude/agents")) {
            let text = read(&path);
            let front = frontmatter(&text).unwrap_or_default();
            let (Some(name), Some(description)) = (front.value("name"), front.value("description"))
            else {
                continue; // Claude Code skips an agent file without a name or description.
            };
            out.push(item(
                root,
                &path,
                "subagent description",
                Load::Startup,
                count(&format!("{name}: {description}")),
            ));
            out.push(item(
                root,
                &path,
                "subagent prompt",
                Load::OnDemand,
                count(body(&text)),
            ));
        }
        out
    }
}

/// A `Read(...)` pattern as a gitignore line anchored at the scan root, or `None` when
/// tokcount cannot place it: `//abs`, `~/home`, and `/settings-relative` patterns.
fn to_gitignore(pattern: &str) -> Option<String> {
    if let Some(rest) = pattern.strip_prefix("./") {
        return Some(format!("/{rest}"));
    }
    if pattern.starts_with('/') || pattern.starts_with('~') || pattern.is_empty() {
        return None;
    }
    Some(pattern.to_string())
}

fn item(root: &Path, path: &Path, part: &'static str, load: Load, tokens: usize) -> Item {
    Item {
        path: display_path(root, path),
        part,
        load,
        tokens,
    }
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_default()
}

/// Add an instruction file and, recursively, the files it imports. An imported file loads
/// together with the file that imports it.
fn add_markdown(
    out: &mut Vec<Item>,
    seen: &mut HashSet<PathBuf>,
    root: &Path,
    path: &Path,
    part: &'static str,
    load: Load,
    count: &dyn Fn(&str) -> usize,
) {
    let mut queue = vec![(path.to_path_buf(), part, 0)];
    while let Some((path, part, depth)) = queue.pop() {
        let Ok(canonical) = path.canonicalize() else {
            continue;
        };
        if !seen.insert(canonical) {
            continue;
        }
        let text = strip_html_comments(&read(&path));
        out.push(item(root, &path, part, load, count(&text)));
        if depth < MAX_IMPORT_DEPTH {
            let base = path.parent().unwrap_or(root);
            for import in imports(&text) {
                queue.push((resolve(base, &import), "import", depth + 1));
            }
        }
    }
}

fn resolve(base: &Path, import: &str) -> PathBuf {
    match import.strip_prefix("~/") {
        Some(rest) => std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_default()
            .join(rest),
        None => base.join(import),
    }
}

/// `@path` imports, outside fenced code blocks and code spans. `\ ` escapes a space.
fn imports(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut fenced = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") || line.trim_start().starts_with("~~~") {
            fenced = !fenced;
            continue;
        }
        if fenced {
            continue;
        }
        let mut in_span = false;
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if c == '`' {
                in_span = !in_span;
            } else if c == '@' && !in_span && (i == 0 || chars[i - 1].is_whitespace()) {
                let mut path = String::new();
                let mut j = i + 1;
                while j < chars.len() {
                    if chars[j] == '\\' && chars.get(j + 1) == Some(&' ') {
                        path.push(' ');
                        j += 2;
                    } else if chars[j].is_whitespace() || chars[j] == '`' {
                        break;
                    } else {
                        path.push(chars[j]);
                        j += 1;
                    }
                }
                let path = path.trim_end_matches(['.', ',', ';', ':', ')']);
                if !path.is_empty() && !path.starts_with('"') {
                    found.push(path.to_string());
                }
                i = j;
                continue;
            }
            i += 1;
        }
    }
    found
}

/// Remove block-level HTML comments; keep comments inside fenced code blocks.
fn strip_html_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut fenced = false;
    let mut in_comment = false;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim();
        if !in_comment && (trimmed.starts_with("```") || trimmed.starts_with("~~~")) {
            fenced = !fenced;
        }
        if !fenced && !in_comment && trimmed.starts_with("<!--") {
            in_comment = true;
        }
        if in_comment {
            if trimmed.ends_with("-->") {
                in_comment = false;
            }
            continue;
        }
        out.push_str(line);
    }
    out
}

/// The top-level keys of a YAML frontmatter block. Only simple `key: value` lines and
/// indented continuation lines are read; this is not a full YAML parser.
#[derive(Default)]
struct Frontmatter(Vec<(String, String)>);

impl Frontmatter {
    fn has(&self, key: &str) -> bool {
        self.0.iter().any(|(k, _)| k == key)
    }

    fn value(&self, key: &str) -> Option<String> {
        self.0
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
    }
}

fn frontmatter(text: &str) -> Option<Frontmatter> {
    let rest = text.strip_prefix("---")?;
    let end = rest.find("\n---")?;
    let mut keys: Vec<(String, String)> = Vec::new();
    for line in rest[..end].lines() {
        if line.starts_with([' ', '\t', '-']) {
            if let Some((_, value)) = keys.last_mut() {
                value.push(' ');
                value.push_str(line.trim());
            }
        } else if let Some((key, value)) = line.split_once(':') {
            let value = value.trim();
            let value = if matches!(value, "|" | ">" | "|-" | ">-") {
                ""
            } else {
                value
            };
            keys.push((
                key.trim().to_string(),
                value.trim_matches(['"', '\'']).to_string(),
            ));
        }
    }
    for (_, value) in &mut keys {
        *value = value.trim().to_string();
    }
    Some(Frontmatter(keys))
}

/// The text after the frontmatter block.
fn body(text: &str) -> &str {
    text.strip_prefix("---")
        .and_then(|rest| rest.find("\n---").map(|end| &rest[end + 4..]))
        .map(|rest| rest.split_once('\n').map_or("", |(_, b)| b))
        .unwrap_or(text)
}

fn markdown_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = WalkBuilder::new(dir)
        .standard_filters(false)
        .build()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
        .map(|e| e.into_path())
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .collect();
    files.sort();
    files
}

/// `<skills>/<name>/SKILL.md`.
fn skill_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path().join("SKILL.md"))
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    files
}

/// `CLAUDE.md` and `CLAUDE.local.md` below the working directory. Claude Code loads each
/// one when it touches a file in that directory. The walk skips git-ignored and hidden paths.
fn subdirectory_instructions(root: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = WalkBuilder::new(root)
        .min_depth(Some(2))
        .filter_entry(|e| e.file_name() != ".git")
        .build()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
        .filter(|e| {
            matches!(
                e.file_name().to_str(),
                Some("CLAUDE.md" | "CLAUDE.local.md")
            )
        })
        .map(|e| e.into_path())
        .collect();
    files.sort();
    files
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str) -> usize {
        text.split_whitespace().count()
    }

    fn write(root: &Path, rel: &str, text: &str) {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn find<'a>(items: &'a [Item], path: &str, part: &str) -> &'a Item {
        items
            .iter()
            .find(|i| i.path == path && i.part == part)
            .unwrap_or_else(|| panic!("no {part} item for {path}: {items:#?}"))
    }

    #[test]
    fn imports_skip_code_and_resolve_escapes() {
        let text =
            "See @README.md and @docs/a\\ b.md.\n`@not/this` x@y.com\n```\n@nor/this\n```\n@last";
        assert_eq!(imports(text), vec!["README.md", "docs/a b.md", "last"]);
    }

    #[test]
    fn html_comments_are_removed_outside_code() {
        let text = "a\n<!-- one\ntwo -->\nb\n```\n<!-- kept -->\n```\n";
        assert_eq!(strip_html_comments(text), "a\nb\n```\n<!-- kept -->\n```\n");
    }

    #[test]
    fn frontmatter_and_body() {
        let text = "---\nname: x\ndescription: >\n  long\n  text\npaths:\n  - \"src/**\"\n---\nBody here\n";
        let f = frontmatter(text).unwrap();
        assert_eq!(f.value("name").as_deref(), Some("x"));
        assert_eq!(f.value("description").as_deref(), Some("long text"));
        assert!(f.has("paths"));
        assert_eq!(body(text), "Body here\n");
        assert_eq!(body("no frontmatter"), "no frontmatter");
    }

    #[test]
    fn deny_patterns_become_root_anchored_gitignore_lines() {
        assert_eq!(to_gitignore("./secrets/**").as_deref(), Some("/secrets/**"));
        assert_eq!(to_gitignore("*.env").as_deref(), Some("*.env"));
        assert_eq!(to_gitignore("//etc/passwd"), None);
        assert_eq!(to_gitignore("~/.ssh/**"), None);
        assert_eq!(to_gitignore("/docs/**"), None);
    }

    #[test]
    fn exclusions_come_from_read_deny_rules() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(
            tmp.path(),
            ".claude/settings.json",
            r#"{"permissions":{"deny":["Read(./secrets/**)","Bash(rm:*)","Read(~/.ssh/**)"]}}"#,
        );
        write(
            tmp.path(),
            ".claude/settings.local.json",
            r#"{"permissions":{"deny":["Read(*.env)"]}}"#,
        );
        let ex = Claude.exclusions(tmp.path()).unwrap();
        assert!(ex.excludes(Path::new("secrets/a/key.txt")));
        assert!(ex.excludes(Path::new("deep/prod.env")));
        assert!(!ex.excludes(Path::new("src/secrets/x.txt")));
        assert!(!ex.excludes(Path::new("main.rs")));
        assert_eq!(ex.rules.len(), 2);
        assert_eq!(ex.unsupported.len(), 1);
        assert!(ex.unsupported[0].contains("~/.ssh"));
    }

    #[test]
    fn context_lists_startup_and_on_demand_items() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        fs::create_dir(root.join(".git")).unwrap();
        write(
            root,
            "CLAUDE.md",
            "one two @docs/guide.md\n<!-- hidden words here -->\n",
        );
        write(root, "docs/guide.md", "three four five @more.md");
        write(root, "docs/more.md", "six");
        write(root, "CLAUDE.local.md", "local");
        write(root, "AGENTS.md", "not loaded because CLAUDE.md exists");
        write(root, ".claude/rules/always.md", "rule text");
        write(
            root,
            ".claude/rules/api.md",
            "---\npaths:\n  - \"src/api/**\"\n---\nscoped rule",
        );
        write(root, "pkg/CLAUDE.md", "sub dir");
        write(
            root,
            ".claude/skills/fmt/SKILL.md",
            "---\nname: fmt\ndescription: Format code\n---\nlong body of the skill",
        );
        write(
            root,
            ".claude/skills/manual/SKILL.md",
            "---\nname: manual\ndescription: x\ndisable-model-invocation: true\n---\nbody",
        );
        write(
            root,
            ".claude/agents/rev.md",
            "---\nname: rev\ndescription: Review code\n---\nYou are a reviewer.",
        );
        write(root, ".claude/agents/broken.md", "no frontmatter");

        let items = Claude.context(root, &words);
        let load = |path, part| find(&items, path, part).load;
        let tokens = |path, part| find(&items, path, part).tokens;

        assert_eq!(tokens("CLAUDE.md", "instructions"), 3);
        assert_eq!(load("docs/guide.md", "import"), Load::Startup);
        assert_eq!(tokens("docs/more.md", "import"), 1);
        assert_eq!(load("CLAUDE.local.md", "instructions"), Load::Startup);
        assert!(!items.iter().any(|i| i.path == "AGENTS.md"));
        assert_eq!(load(".claude/rules/always.md", "rule"), Load::Startup);
        assert_eq!(
            load(".claude/rules/api.md", "path-scoped rule"),
            Load::OnDemand
        );
        assert_eq!(
            load("pkg/CLAUDE.md", "subdirectory instructions"),
            Load::OnDemand
        );
        assert_eq!(
            tokens(".claude/skills/fmt/SKILL.md", "skill description"),
            3
        );
        assert_eq!(tokens(".claude/skills/fmt/SKILL.md", "skill body"), 5);
        assert!(!items
            .iter()
            .any(|i| i.path == ".claude/skills/manual/SKILL.md" && i.part == "skill description"));
        assert_eq!(tokens(".claude/agents/rev.md", "subagent description"), 3);
        assert_eq!(
            load(".claude/agents/rev.md", "subagent prompt"),
            Load::OnDemand
        );
        assert!(!items.iter().any(|i| i.path.contains("broken")));
    }

    #[test]
    fn agents_md_loads_only_without_claude_md() {
        let tmp = tempfile::TempDir::new().unwrap();
        write(tmp.path(), "AGENTS.md", "fallback text");
        let items = Claude.context(tmp.path(), &words);
        assert_eq!(
            find(&items, "AGENTS.md", "instructions").load,
            Load::Startup
        );
    }
}
