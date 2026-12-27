"""Import this first in a script: it makes `railsea` importable without setting PYTHONPATH."""
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
