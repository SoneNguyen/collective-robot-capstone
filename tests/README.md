# Running Tests

Tests use Python's built-in `unittest` framework.

> Note: `tests/` is listed in `.gitignore`, so this folder stays local unless you remove that entry.

## Run the full test suite

```bash
uv run python -m unittest discover -s tests -v
```

## Run a single test module

```bash
uv run python -m unittest tests.test_config -v
uv run python -m unittest tests.test_kinematics -v
uv run python -m unittest tests.test_robot -v
uv run python -m unittest tests.test_world -v
uv run python -m unittest tests.test_mapper -v
uv run python -m unittest tests.test_planner -v
uv run python -m unittest tests.test_controller -v
uv run python -m unittest tests.test_renderer -v
uv run python -m unittest tests.test_main -v
```

## Run a single test method

```bash
uv run python -m unittest tests.test_main.MainTests.test_main_immediately_replans_when_remaining_path_hits_c_obs -v
```

## Headless environments (CI / no display)

Pygame tests mock drawing calls, so no display is normally required. If running rendering snippets without a window server, set `SDL_VIDEODRIVER=dummy`:

- **PowerShell**:
  ```powershell
  $env:SDL_VIDEODRIVER="dummy"; uv run python -m unittest discover -s tests -v
  ```
- **Bash / zsh**:
  ```bash
  SDL_VIDEODRIVER=dummy uv run python -m unittest discover -s tests -v
  ```
