"""Thin compatibility shim — real CLI lives in tinylm/cli.py.
Canonical usage: `pip install -e .` then `tinylm demo`, or `python -m tinylm demo`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tinylm.cli import main

if __name__ == "__main__":
    main()
