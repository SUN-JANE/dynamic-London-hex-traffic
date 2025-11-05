from __future__ import annotations

"""Master quick-start runner for the Lewisham pipeline.

Edit only config/quickstart.yaml (or pass --config to point elsewhere).
This script orchestrates:
  1) Hex grid generation (only if units.type == 'hex')
  2) POI → unit counts (keeps all categories)
  3) Trajectories → dwell-aware hourly metrics

Switching units:
  - HEX:    set units.type: hex and units.path to grid_hex500.parquet
            (run step 1 once to generate it)
  - LSOA:   set units.type: polygon, units.path to your LSOA file, units.id_field
  - EDGES:  set units.type: road_edge, units.path, units.id_field, (optional) units.buffer_m
"""

import argparse
import subprocess
import sys
from pathlib import Path

import os
import os
import sys as _sys

# Ensure project root is importable when running as a script via file path
if __package__ in (None, ""):
    _sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.io import load_config, logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Quick start orchestrator")
    p.add_argument("--config", type=Path, default=Path("config/quickstart.yaml"))
    p.add_argument("--skip-grid", action="store_true", help="Skip grid generation even if units.type == hex")
    p.add_argument("--only", choices=["grid", "poi", "traj"], help="Run only a single step")
    p.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    return p.parse_args()


def run(cmd: list[str], dry: bool = False) -> None:
    logger.info("RUN: %s", " ".join(cmd))
    if dry:
        return
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    python = sys.executable

    units = cfg.get("units", {})
    units_type = units.get("type", "hex")
    out_dir = Path(cfg.get("paths", {}).get("out", "output1"))

    # 1) Grid generation (HEX only)
    do_grid = (units_type == "hex") and (not args.skip_grid)
    if args.only:
        do_grid = (args.only == "grid")
    if do_grid:
        grid_path = out_dir / "grid_hex500.parquet"
        if grid_path.exists() and not args.only:
            logger.info("Grid already exists: %s (skipping)", grid_path)
        else:
            run([python, "processing/00_make_grid.py", "--config", str(args.config)], dry=args.dry_run)

    # 2) POI → unit counts
    do_poi = (args.only is None) or (args.only == "poi")
    if do_poi:
        run([python, "processing/01_poi_features.py", "--config", str(args.config)], dry=args.dry_run)

    # 3) Trajectories → hourly metrics
    do_traj = (args.only is None) or (args.only == "traj")
    if do_traj:
        # Respect metrics.write_fact in config; script also supports --write_fact
        write_fact = bool(cfg.get("metrics", {}).get("write_fact", False))
        cmd = [python, "processing/02_traj_points.py", "--config", str(args.config)]
        if write_fact:
            cmd.append("--write_fact")
        run(cmd, dry=args.dry_run)

    logger.info("Quick start run complete")


if __name__ == "__main__":
    main()
