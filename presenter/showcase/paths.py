"""Where everything lives. The app reads the repository; it never writes to it."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]          # presenter/
REPO = APP_DIR.parent                                    # repository root
DECK_DIR = APP_DIR / "deck"
SRC = REPO / "src"

# The pipeline package is installed in editable mode by scripts/setup_env.*; this keeps the
# app working when it is not (a plain clone with the dependencies installed).
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

FINAL = REPO / "final"
FIGURES = FINAL / "figures"
RUN_HISTORY = FINAL / "run_history.jsonl"
RESULTS = REPO / "results"
ARTIFACTS = REPO / "artifacts"
DATA = REPO / "data"
CONFIGS = REPO / "configs"


def repo_path(rel: str | Path) -> Path:
    return REPO / Path(rel)


def rel(path: Path) -> str:
    """Repository-relative path with forward slashes, for display."""
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(path)
