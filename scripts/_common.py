"""Shared command-line handling for the pipeline scripts."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from devcrit.config import load_config  # noqa: E402


def parser(doc):
    """Argument parser with the options every script has."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="configuration file (default: config.yaml)")
    p.add_argument("--overwrite", action="store_true", help="recompute even if outputs exist")
    return p


def parse(p):
    """(arguments, configuration); p: a parser, or the docstring of a script without options of its own."""
    args = (parser(p) if isinstance(p, str) else p).parse_args()
    return args, load_config(args.config)
