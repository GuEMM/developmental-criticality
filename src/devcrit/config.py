"""Load the configuration file and resolve its paths relative to the folder it is in."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    """The configuration as a dict, with the entries of `paths` as absolute Path objects."""
    path = Path(path) if path else REPO_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    root = path.resolve().parent
    cfg["paths"] = {k: (root / v).resolve() for k, v in cfg["paths"].items()}
    return cfg
