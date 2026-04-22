# Public GitHub Cleanup Checklist

## Do this before sharing links with recruiters or faculty

- Remove `.DS_Store`, committed virtual environments, package caches, generated checkpoints, raw slurm outputs, and vendored dependency folders.
- Add `.gitignore` entries for outputs, checkpoints, logs, `.julia_depot`, `.envs`, local data, and OS files.
- Replace hardcoded personal/HPC paths with environment variables or config examples.
- Add `LICENSE` to every repo you want reused.
- Add `CITATION.cff` for research-oriented repositories.
- Add `environment.yml`, `pyproject.toml`, or `requirements.txt`, but not three contradictory dependency stories.
- Add one command that runs a small smoke test.
- Add one command that reproduces a reported result.
- Add screenshots or plots where visual output matters.
- Add a `docs/` folder only when it contains actual documentation, not a junk drawer wearing glasses.
- Archive repos that are empty, duplicated, or abandoned.

## README quality bar

A polished README should include:

- A one-paragraph summary.
- A short explanation of why the project exists.
- Install instructions.
- Minimal demo command.
- Expected output.
- Repository layout.
- Results or screenshots.
- Limitations.
- Citation/license.

## Commit hygiene

Before publicizing:

```bash
git status
git grep -n "jmcguig\|/Users/\|/nfs/\|TOKEN\|API_KEY\|SECRET\|PASSWORD"
find . -name ".DS_Store" -o -name "*.pyc" -o -name "__pycache__"
```

If secrets were ever committed, rotating the key is not optional. The internet is not a forgiving place; it is a raccoon with fiber optic cable.
