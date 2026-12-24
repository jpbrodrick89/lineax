# Working on Lineax

Read [CONTRIBUTING.md](CONTRIBUTING.md) before making changes. In particular, it covers which branch to target (usually `dev`, not `main`), the abstract/final pattern, and disclosing AI use.

## Running tests

- The full test suite takes over an hour, and some individual test files take many minutes, so leave the full suite to CI. Run the tests relevant to your change, e.g. `uv run python -m pytest tests/test_x.py -k name`.
- Match the amount of testing to the change: a new feature needs much more than a small fix. For changes to error messages, docstrings or docs, search `tests/` for the old wording and run only the tests that match.
- Say which tests you ran.
