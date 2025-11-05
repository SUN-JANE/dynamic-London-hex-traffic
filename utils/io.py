from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Missing dependency 'pyyaml'. Please install it in the conda environment.") from exc

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("dynamic_land")
    logger.warning("loguru not installed; falling back to standard logging")

_PLACEHOLDER_PATTERN = re.compile(r"\$\{([^}]+)\}")


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load YAML config and resolve ${section.key} placeholders."""

    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file must define a mapping at the top level")

    cfg = _expand_placeholders(cfg)

    return cfg


def ensure_output_dir(cfg: Dict[str, Any]) -> Path:
    """Create the output directory declared in the config if needed."""

    out_dir = Path(cfg.get("paths", {}).get("out", "")).expanduser()
    if not out_dir:
        raise ValueError("paths.out is missing from the config")

    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def resolve_path(cfg: Dict[str, Any], key: str) -> Path:
    """Resolve a named path from config.paths.* to a Path object."""

    paths = cfg.get("paths", {})
    if key not in paths:
        raise KeyError(f"paths.{key} not defined in config")
    return Path(paths[key]).expanduser()


def _expand_placeholders(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively expand ${section.key} placeholders using the config itself."""

    def lookup(token: str) -> Any:
        parts = token.split(".")
        current: Any = cfg
        for part in parts:
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                raise KeyError(f"Unable to resolve placeholder '${{{token}}}'")
        return current

    def expand(value: Any) -> Any:
        if isinstance(value, str):
            def _replace(match: re.Match[str]) -> str:
                resolved = lookup(match.group(1))
                if isinstance(resolved, (str, Path)):
                    return str(resolved)
                return str(resolved)

            return _PLACEHOLDER_PATTERN.sub(_replace, value)
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        if isinstance(value, list):
            return [expand(v) for v in value]
        return value

    return expand(cfg)
