#!/usr/bin/env python3
"""Loader for Bloomspace-PCA TOML deployment configuration files."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import sys
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "local.toml"


def load_deployment_config(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[Path, dict[str, Any]]:
    """Read a deployment TOML file and return (resolved_path, config_dict)."""
    resolved = config_path if config_path.is_absolute() else (Path.cwd() / config_path).resolve()
    if not resolved.is_file():
        # Look up config_path relative to the repository root if not found in cwd.
        repo_candidate = (REPO_ROOT / config_path).resolve()
        if repo_candidate.is_file():
            resolved = repo_candidate
        else:
            raise FileNotFoundError(f"Deployment config file not found: {config_path}")

    with resolved.open("rb") as handle:
        raw = tomllib.load(handle)

    if not isinstance(raw, dict):
        raise ValueError(f"Invalid deployment config format in {resolved}")

    # Default use_tls to True when omitted from the config file.
    if "use_tls" in raw:
        use_tls = bool(raw["use_tls"])
    elif "insecure" in raw:
        use_tls = not bool(raw["insecure"])
    else:
        use_tls = True

    config = dict(raw)
    config["use_tls"] = use_tls
    return resolved, config


def resolve_repo_path(value: str | None, repo_root: Path = REPO_ROOT) -> str:
    """Resolve value relative to repo_root unless value is an absolute path."""
    if not value:
        return ""
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((repo_root / path).resolve())


def main() -> int:
    """Print variable assignments for a deployment config file."""
    parser = argparse.ArgumentParser(description="Resolve a Bloomspace-PCA deployment TOML config.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--shell", action="store_true", help="Emit shell variable assignments.")
    args = parser.parse_args()

    resolved_path, cfg = load_deployment_config(args.config)

    values = {
        "DEPLOY_CONFIG_FILE": str(resolved_path),
        "DEPLOY_DESCRIPTION": str(cfg.get("description", "")),
        "DEPLOY_SUPERLINK_ADDRESS": str(cfg.get("superlink_address", "127.0.0.1:9092")),
        "DEPLOY_CONTROL_ADDRESS": str(cfg.get("control_address", "127.0.0.1:9093")),
        "DEPLOY_FLEET_BIND_HOST": str(cfg.get("fleet_bind_host", "127.0.0.1")),
        "DEPLOY_FLEET_BIND_PORT": str(cfg.get("fleet_bind_port", 9092)),
        "DEPLOY_CONTROL_BIND_HOST": str(cfg.get("control_bind_host", "127.0.0.1")),
        "DEPLOY_CONTROL_BIND_PORT": str(cfg.get("control_bind_port", 9093)),
        "DEPLOY_USE_TLS": "true" if bool(cfg["use_tls"]) else "false",
        "DEPLOY_ROOT_CERTIFICATES": resolve_repo_path(cfg.get("root_certificates")),
        "DEPLOY_SERVER_CERTFILE": resolve_repo_path(cfg.get("server_certfile")),
        "DEPLOY_SERVER_KEYFILE": resolve_repo_path(cfg.get("server_keyfile")),
    }

    if args.shell:
        for key, val in values.items():
            print(f"{key}={shlex.quote(val)}")
    else:
        for key, val in values.items():
            print(f"{key}: {val}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
