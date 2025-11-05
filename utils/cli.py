from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from .io import load_config, logger


def add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, type=Path, help="Path to YAML configuration file")


def parse_config(path: Path) -> dict:
    logger.info(f"Loading configuration from {path}")
    return load_config(path)


def base_parser(description: Optional[str] = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    add_config_argument(parser)
    return parser
