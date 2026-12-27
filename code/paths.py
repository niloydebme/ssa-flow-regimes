"""Folders of the repository."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "results"
FIELD = ROOT / "data" / "field"
FIGURES = ROOT / "figures"
BUILD = ROOT / "build"
