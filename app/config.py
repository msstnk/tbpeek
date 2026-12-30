"""JSON config file (`~/.config/tbpeek.json`); command line values override it."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "logdir": [],
    "bind": "127.0.0.1:8000",
    "workers": 0,
    "cache_dir": None,  # None: ~/.cache/tbpeek/<hash>
    "no_cache": False,
}
_TYPES = {"logdir": list, "bind": str, "workers": int, "cache_dir": str, "no_cache": bool}


def config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    return (Path(xdg) if xdg else Path.home() / ".config") / "tbpeek.json"


def split_bind(bind: str) -> tuple[str, int]:
    """'host:port' or '[v6]:port'."""
    host, sep, port = bind.rpartition(":")
    if not sep or not host or not port.isdigit():
        raise ValueError(f"bind must be host:port: {bind!r}")
    return host.strip("[]"), int(port)


def _join_bind(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot read {path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path}: must be a JSON object")
    for key, value in data.items():
        if key not in _TYPES:
            raise ValueError(f"{path}: unknown key {key!r}")
        if key == "logdir" and isinstance(value, str):
            value = data[key] = [value]
        if value is not None and type(value) is not _TYPES[key]:
            raise ValueError(f"{path}: {key!r} must be {_TYPES[key].__name__}")
    if not all(isinstance(d, str) for d in data.get("logdir") or []):
        raise ValueError(f"{path}: 'logdir' must be a list of strings")

    # Relative paths in the file are relative to the file, not to the cwd
    def resolve(p: str) -> str:
        return str(path.parent / Path(p).expanduser())

    if data.get("logdir"):
        data["logdir"] = [resolve(d) for d in data["logdir"]]
    if data.get("cache_dir"):
        data["cache_dir"] = resolve(data["cache_dir"])
    return {k: v for k, v in data.items() if v is not None}


def load_settings(cli: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Merge defaults < config file < CLI (None = not given).

    Returns (settings, content for a new config file, or None if one exists).
    """
    def absolute(p: str | Path) -> str:
        return str(Path(p).expanduser().absolute())

    path = config_path()
    exists = path.exists()
    given = {k: v for k, v in cli.items() if v is not None}
    if "logdir" in given:
        given["logdir"] = [absolute(p) for p in given["logdir"]]
    if "cache_dir" in given:
        given["cache_dir"] = absolute(given["cache_dir"])

    settings = {**DEFAULTS, **(_read(path) if exists else {})}
    host, port = split_bind(settings["bind"])
    if "host" in given or "port" in given:
        given["bind"] = _join_bind(given.pop("host", host), given.pop("port", port))
    if "cache_dir" in given:
        settings["no_cache"] = False
    settings.update(given)
    return settings, None if exists else given


def create_config(content: dict[str, Any]) -> None:
    """Write a new config file; never overwrites."""
    path = config_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            json.dump(content, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"Created {path}")
    except OSError as e:
        print(f"Warning: could not create {path}: {e}")
