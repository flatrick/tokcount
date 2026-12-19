# Friction log

## F-001: A repository with no commits cannot obey the worktree rule

- **Date:** 2026-12-16
- **Observation:** The work rules say that each branch lives in a git worktree. The repository had no commits, thus a new branch had no base.
- **Evidence:** `git log --oneline --all` printed nothing at the start of the task. All source files were untracked or only staged.
- **Cause:** Inferred. The project files were created, but no first commit followed. The failure of `git worktree add` itself is NOT RE-DERIVED.
- **Effect:** The task stopped for a question to the user. A baseline commit on local `main` (`356ded8`) was necessary first.
- **Status:** Resolved for this repository by the baseline commit. The rule does not cover this case.
