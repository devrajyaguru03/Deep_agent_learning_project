# Project-wide agent instructions

These instructions apply to the entire project and every development phase.

## Code generation and testing

1. After generating or changing application code, create or update automated tests for the affected behavior.
2. Keep all test files, test cases, fixtures, and test data together in the root `tests/` folder. Create this folder if it does not exist. Do not scatter tests alongside application code.
3. Use pytest and name test files `test_*.py` and test functions `test_*`. Keep shared fixtures in `tests/conftest.py` when needed.
4. Cover the expected behavior, relevant edge cases, and failure cases for the changes. Mock external services so tests do not require live API calls or real credentials.
5. Run the relevant tests with `uv run pytest tests/` and fix failures caused by the changes before declaring the phase complete.

## Phase completion

- After implementation and the required tests pass, explicitly tell the user: "Phase <name or number> is completed."
- Briefly state what was implemented and which tests passed.
- If tests fail or cannot run, report the failure or blocker and do not claim the phase is completed.
