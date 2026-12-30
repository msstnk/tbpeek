"""CLI entrypoint: python -m app --logdir <dir> [<dir> ...] --port 8000 [--host 0.0.0.0]

Values not given on the command line come from ~/.config/tbpeek.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

from app.config import config_path, create_config, load_settings, split_bind
from app.main import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app",
        description="Mobile-first TensorBoard scalar log viewer (read-only).",
    )
    parser.add_argument(
        "--logdir",
        nargs="+",
        action="extend",
        help="Root directories containing TensorBoard event files.",
    )
    parser.add_argument(
        "--port",
        type=int,
        help="Port to bind the HTTP server (default: 8000).",
    )
    parser.add_argument(
        "--host",
        type=str,
        help="Host address to bind (default: 127.0.0.1; use 0.0.0.0 for LAN/proxy).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Startup multiprocessing worker count (0 = auto based on CPU cores).",
    )
    parser.add_argument(
        "--cache-dir",
        help="Custom disk cache directory outside logdir (default: ~/.cache/tbpeek/<hash>).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        default=None,
        help="Disable persistent disk cache on startup.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg, new_config = load_settings(vars(args))
        host, port = split_bind(cfg["bind"])
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

    if not cfg["logdir"]:
        print(f"Error: no logdir; pass --logdir or set it in {config_path()}", file=sys.stderr)
        return 2
    for logdir in cfg["logdir"]:
        if not Path(logdir).is_dir():
            print(f"Error: logdir is not an existing directory: {logdir}", file=sys.stderr)
            return 2
    if new_config is not None:
        create_config(new_config)

    cache_dir = None if cfg["no_cache"] else cfg["cache_dir"] or "auto"
    app = create_app(logdir=cfg["logdir"], cache_dir=cache_dir, workers=cfg["workers"])
    uvicorn.run(app, host=host, port=port)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
