#!/usr/bin/env python3
"""Standard-library loader for Bloomspace-PCA deployment profiles (config/deployments.toml)."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import sys
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "deployments.toml"


def load_deployment_profile(
    profile_name: str | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> tuple[str, dict[str, Any]]:
    """Load a named deployment profile from TOML config and return (resolved_name, profile_dict)."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Deployment config file not found: {config_path}")

    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)

    profiles = raw.get("profiles", {})
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError(f"No [profiles.*] entries found in {config_path}")

    resolved_name = profile_name or str(raw.get("default_profile", "local"))
    if resolved_name not in profiles:
        available = ", ".join(sorted(profiles.keys()))
        raise KeyError(
            f"Deployment profile {resolved_name!r} not found in {config_path}. "
            f"Available profiles: {available}"
        )

    profile = dict(profiles[resolved_name])
    return resolved_name, profile


def resolve_repo_path(value: str | None, repo_root: Path = REPO_ROOT) -> str:
    """Resolve a path relative to the repository root if it is not already absolute."""
    if not value:
        return ""
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((repo_root / path).resolve())


def main() -> int:
    """Emit shell-safe environment assignments for a deployment profile (for sourcing in bash scripts)."""
    parser = argparse.ArgumentParser(description="Resolve a Bloomspace-PCA deployment profile.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--use-lan", action="store_true")
    parser.add_argument("--shell", action="store_true", help="Emit shell variable assignments.")
    args = parser.parse_args()

    name, prof = load_deployment_profile(args.profile, args.config)
    fleet_addr = str(
        prof.get("superlink_lan_address")
        if args.use_lan and prof.get("superlink_lan_address")
        else prof.get("superlink_fleet_address", "127.0.0.1:9092")
    )

    values = {
        "DEPLOY_PROFILE": name,
        "DEPLOY_DESCRIPTION": str(prof.get("description", "")),
        "DEPLOY_FLEET_ADDRESS": fleet_addr,
        "DEPLOY_LAN_ADDRESS": str(prof.get("superlink_lan_address", "")),
        "DEPLOY_CONTROL_ADDRESS": str(prof.get("superlink_control_address", "127.0.0.1:9093")),
        "DEPLOY_FLEET_BIND_HOST": str(prof.get("fleet_bind_host", "127.0.0.1")),
        "DEPLOY_FLEET_BIND_PORT": str(prof.get("fleet_bind_port", 9092)),
        "DEPLOY_CONTROL_BIND_HOST": str(prof.get("control_bind_host", "127.0.0.1")),
        "DEPLOY_CONTROL_BIND_PORT": str(prof.get("control_bind_port", 9093)),
        "DEPLOY_ROOT_CERTIFICATES": resolve_repo_path(prof.get("root_certificates")),
        "DEPLOY_SERVER_CERTFILE": resolve_repo_path(prof.get("server_certfile")),
        "DEPLOY_SERVER_KEYFILE": resolve_repo_path(prof.get("server_keyfile")),
        "DEPLOY_SSH_TUNNEL_HOST": str(prof.get("ssh_tunnel_host", "")),
        "DEPLOY_SSH_TUNNEL_PORT": str(prof.get("ssh_tunnel_local_port", 19092)),
        "DEPLOY_INSECURE": "true" if bool(prof.get("insecure", False)) else "false",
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
