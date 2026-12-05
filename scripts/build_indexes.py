#!/usr/bin/env python
"""Thin wrapper around `python -m modellens.cli build-indexes` (all options are passed through).

Example:  python scripts/build_indexes.py --help
"""
import sys

from modellens.cli import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    glob_opts = []  # allow `--mode research` anywhere: move it before the subcommand
    if "--mode" in argv:
        i = argv.index("--mode")
        glob_opts, argv = argv[i : i + 2], argv[:i] + argv[i + 2 :]
    sys.exit(main([*glob_opts, "build-indexes", *argv]))
