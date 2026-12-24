# Working on Lineax

Read [CONTRIBUTING.md](CONTRIBUTING.md) before making changes. In particular, it covers which branch to target (usually `dev`, not `main`), the abstract/final pattern, and disclosing AI use.

## Running tests

- Run only the tests for the behaviour you changed, by name: `uv run python -m pytest tests/test_x.py -k name`. Aim for under a minute.
- Don't run whole test files "to be safe", in the foreground or background. Some take many minutes. CI runs the full suite.
- For changes to error messages, docstrings or docs: search `tests/` for the old wording, run only the tests that match, and stop there.
- Don't delay a commit or push for broader test runs. Say what you didn't run.
