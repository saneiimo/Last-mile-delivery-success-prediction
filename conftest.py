"""Pytest root configuration.

Adds the project root to sys.path so that ``import src.*`` works in all
test modules without requiring an editable install.
"""

import sys
from pathlib import Path

# Insert the project root (the directory that contains src/) at the front of
# sys.path if it is not already present.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
