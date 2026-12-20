"""CLI entrypoint: python -m app --logdir <dir> --port 8000 [--host 0.0.0.0]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

from app.main import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app",
        description="Mobile-first TensorBoard scalar log viewer (read-only).",
    )
    parser.add_argument(
        "--logdir",
        required=True,
        type=Path,
        help="Root directory containing TensorBoard event files.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind the HTTP server (default: 8000).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host address to bind (default: 127.0.0.1; use 0.0.0.0 for LAN/proxy).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Startup multiprocessing worker count (0 = auto based on CPU cores).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Custom disk cache directory outside logdir (default: ~/.cache/tb_mobile_viewer/<hash>).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable persistent disk cache on startup.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logdir: Path = args.logdir
    if not logdir.exists() or not logdir.is_dir():
        print(f"Error: --logdir is not an existing directory: {logdir}", file=sys.stderr)
        return 2

    cache_dir: Path | str | None
    if args.no_cache:
        cache_dir = None
    elif args.cache_dir is not None:
        cache_dir = args.cache_dir
    else:
        cache_dir = "auto"

    app = create_app(logdir=logdir, cache_dir=cache_dir, workers=args.workers)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
