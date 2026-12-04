#!/usr/bin/env python3
"""Pre-flight checklist for Bloomspace-PCA server, client, and submit roles.

Invoked via `--dry-run` in `scripts/run_superlink.sh`, `scripts/run_supernode.sh`,
and `scripts/run_federated.sh`, or directly via `.venv/bin/python scripts/preflight.py`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import errno
import gzip
import json
import os
from pathlib import Path
import platform
import shlex
import socket
import ssl
import subprocess
import sys
import time
from typing import Optional

from deployment_config import (
    DEFAULT_CONFIG_PATH,
    REPO_ROOT,
    load_deployment_config,
    resolve_repo_path,
)

DEFAULT_DATASETS = [
    "testData_1transposed.tsv.gz",
    "testData_2transposed.tsv.gz",
    "testData_3transposed.tsv.gz",
    "testData_4transposed.tsv.gz",
]

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


@dataclass
class CheckItem:
    """Result of one checklist item."""

    category: str
    name: str
    status: str  # "PASS", "WARN", "FAIL"
    required: str
    detail: str
    remediation: Optional[str] = None


@dataclass
class ReadinessReport:
    """Checklist report for a node."""

    role: str  # "server", "client", "submit"
    hostname: str
    local_ips: list[str]
    config_file: str
    target_address: str
    tls_enabled: bool
    is_local_mode: bool
    overall_status: str  # "READY", "WAITING_FOR_SUPERLINK", "NOT_READY"
    site_inventory: dict[str, str] = field(default_factory=dict)
    checks: list[CheckItem] = field(default_factory=list)

    def add(
        self,
        category: str,
        name: str,
        status: str,
        required: str,
        detail: str,
        remediation: Optional[str] = None,
    ) -> None:
        """Append a checklist item to the report."""
        self.checks.append(
            CheckItem(
                category=category,
                name=name,
                status=status,
                required=required,
                detail=detail,
                remediation=remediation,
            )
        )


def is_loopback_host(host: str) -> bool:
    """Return True if the host refers to localhost / loopback."""
    return host.strip().lower() in LOOPBACK_HOSTS


def get_local_ips() -> list[str]:
    """Discover non-loopback local IPv4 addresses on this machine."""
    ips: list[str] = []
    try:
        out = subprocess.check_output(
            ["hostname", "-I"], text=True, stderr=subprocess.DEVNULL, timeout=2
        ).strip()
        for token in out.split():
            if ":" not in token and token != "127.0.0.1":
                ips.append(token)
    except Exception:
        pass
    if not ips:
        try:
            ips.append(socket.gethostbyname(socket.gethostname()))
        except Exception:
            ips.append("127.0.0.1")
    return ips


def parse_host_port(address: str, default_port: int = 9092) -> tuple[str, int]:
    """Parse a 'host:port' string into (host, port)."""
    if ":" in address:
        host, port_str = address.rsplit(":", 1)
        return host.strip(), int(port_str.strip())
    return address.strip(), default_port


def check_python_and_flower(
    report: ReadinessReport,
    repo_root: Path,
    required_binaries: list[str],
    category: str = "1. Local Software & Ports",
) -> None:
    """Verify Python 3.11+ runtime and required Flower binaries in .venv."""
    py_ver = platform.python_version()
    report.site_inventory["python"] = f"Python {py_ver} ({sys.executable})"
    if sys.version_info >= (3, 11):
        report.add(
            category,
            "Python runtime",
            "PASS",
            "Python 3.11+ available",
            f"Python {py_ver} at {sys.executable}",
        )
    else:
        report.add(
            category,
            "Python runtime",
            "FAIL",
            "Python 3.11+ available",
            f"Python {py_ver} is too old",
            "Install uv and run `uv sync --frozen --python 3.13` in the repository root.",
        )

    venv_bin = repo_root / ".venv" / "bin"
    missing = [b for b in required_binaries if not (venv_bin / b).is_file()]
    if not missing:
        flwr_bin = venv_bin / "flwr"
        flwr_version = "installed"
        if flwr_bin.is_file():
            try:
                out = subprocess.check_output(
                    [str(flwr_bin), "--version"],
                    text=True,
                    stderr=subprocess.STDOUT,
                    timeout=5,
                ).strip()
                flwr_version = out.splitlines()[0] if out else "installed"
            except Exception:
                pass
        report.site_inventory["flower"] = f"{flwr_version} ({venv_bin})"
        report.add(
            category,
            "Flower virtual environment",
            "PASS",
            f".venv containing executable {', '.join(required_binaries)}",
            f"{flwr_version} found in {venv_bin}",
        )
    else:
        report.site_inventory["flower"] = f"MISSING ({', '.join(missing)})"
        report.add(
            category,
            "Flower virtual environment",
            "FAIL",
            f".venv containing executable {', '.join(required_binaries)}",
            f"Missing in {venv_bin}: {', '.join(missing)}",
            "Run `uv sync --frozen --python 3.13` in the repository root.",
        )


def check_local_port_free(
    report: ReadinessReport,
    host: str,
    port: int,
    label: str,
    purpose: str,
    remediation: str,
    category: str = "1. Local Software & Ports",
    fail_if_busy: bool = False,
) -> None:
    """Check whether a local TCP bind port is available."""
    bind_host = "0.0.0.0" if host in ("0.0.0.0", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((bind_host, port))
            report.add(
                category,
                f"{label} ({host}:{port})",
                "PASS",
                purpose,
                f"Port {port} is free on {host}",
            )
        except OSError as exc:
            report.add(
                category,
                f"{label} ({host}:{port})",
                "FAIL" if fail_if_busy else "WARN",
                purpose,
                f"Port {port} is already in use on {host} ({exc.strerror})",
                remediation,
            )


def check_clock_sync(
    report: ReadinessReport,
    category: str = "1. Local Software & Ports",
) -> None:
    """Check system clock NTP synchronization via timedatectl."""
    try:
        out = subprocess.check_output(
            ["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip().lower()
    except Exception:
        return

    if out == "yes":
        report.add(
            category,
            "System clock NTP synchronization",
            "PASS",
            "System clock synchronized via NTP (<= 5s skew allowed by Flower)",
            "System clock synchronized: yes",
        )
    else:
        report.add(
            category,
            "System clock NTP synchronization",
            "WARN",
            "System clock synchronized via NTP (<= 5s skew allowed by Flower)",
            f"System clock synchronized: {out or 'no'} — Flower rejects SuperNodes >5s ahead of SuperLink",
            "Synchronize system clock with NTP (`sudo timedatectl set-ntp true` or `sudo hwclock -s`) on server and client machines.",
        )


def check_data_and_output(
    report: ReadinessReport,
    partition_id: int,
    data_dir: Path,
    data_file: Optional[str],
    output_dir: Path,
) -> None:
    """Verify client genotype dataset readability/sample count and output directory write access."""
    category = "2. Local Dataset & Storage"

    if data_file:
        explicit_path = Path(data_file)
        if explicit_path.is_file():
            dataset_path = explicit_path
        elif data_dir.is_file():
            dataset_path = data_dir
        else:
            dataset_path = data_dir / data_file
    elif data_dir.is_file():
        dataset_path = data_dir
    else:
        dataset_path = data_dir / DEFAULT_DATASETS[partition_id % len(DEFAULT_DATASETS)]

    if dataset_path.is_file():
        size_mb = dataset_path.stat().st_size / (1024 * 1024)
        sample_count = None
        parse_error = None
        try:
            opener = gzip.open if dataset_path.suffix == ".gz" else open
            with opener(dataset_path, "rt", encoding="utf-8", errors="replace") as handle:
                header = handle.readline().strip()
                first_row = handle.readline().strip()
                if not header or not first_row:
                    parse_error = "File is empty or missing data rows"
                else:
                    header_cols = header.split("\t")
                    row_cols = first_row.split("\t")
                    sample_count = max(len(header_cols), len(row_cols) - 1)
        except Exception as exc:
            parse_error = str(exc)

        if parse_error:
            report.site_inventory["dataset"] = f"UNREADABLE ({dataset_path})"
            report.add(
                category,
                "Genotype dataset file",
                "FAIL",
                "Readable tab-delimited .tsv or .tsv.gz file (features x samples)",
                f"Cannot parse {dataset_path}: {parse_error}",
                "Verify the dataset is a valid tab-delimited .tsv or gzipped .tsv.gz matrix.",
            )
        else:
            report.site_inventory["dataset"] = (
                f"{dataset_path} ({size_mb:.2f} MB, {sample_count} samples)"
            )
            report.add(
                category,
                "Genotype dataset file",
                "PASS",
                "Readable tab-delimited .tsv or .tsv.gz file (features x samples)",
                f"Found {dataset_path} ({size_mb:.2f} MB, {sample_count} samples detected)",
            )
    else:
        report.site_inventory["dataset"] = f"MISSING ({dataset_path})"
        report.add(
            category,
            "Genotype dataset file",
            "FAIL",
            "Readable tab-delimited .tsv or .tsv.gz file (features x samples)",
            f"Dataset file not found at {dataset_path}",
            f"Place your genotype matrix at {dataset_path} or pass `--data-dir <DIR> --data-file <FILE>`.",
        )

    client_out_dir = output_dir / f"client_{partition_id}"
    report.site_inventory["output_dir"] = str(client_out_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        probe = output_dir / f".preflight_write_probe_{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        report.add(
            category,
            "Output directory write access",
            "PASS",
            "Writable output directory for local PCs and intermediate state",
            f"Writable at {output_dir} (writes results to client_{partition_id}/)",
        )
    except Exception as exc:
        report.add(
            category,
            "Output directory write access",
            "FAIL",
            "Writable output directory for local PCs and intermediate state",
            f"Cannot write to {output_dir}: {exc}",
            "Pass a writable `--output-dir <PATH>` or fix directory permissions.",
        )


def check_server_tls(
    report: ReadinessReport,
    use_tls: bool,
    server_certfile: Path,
    server_keyfile: Path,
    ca_certfile: Path,
    config_display: str,
) -> None:
    """Check server TLS certificate, key, and CA files, or record a warning when TLS is off."""
    category = "2. Security & TLS"
    if not use_tls:
        report.site_inventory["tls"] = "DISABLED (plaintext mode — local testing only)"
        report.add(
            category,
            "TLS encryption (use_tls = false)",
            "WARN",
            "TLS 1.3 enabled for multi-machine deployments",
            "TLS IS DISABLED — all server/client traffic will be sent in unencrypted plaintext!",
            "Use plaintext mode ONLY for local testing. For distributed runs, set `use_tls = true` in your config.",
        )
        return

    report.site_inventory["tls"] = f"Enabled (cert={server_certfile}, ca={ca_certfile})"
    missing = [
        (label, path)
        for label, path in [
            ("Server certificate", server_certfile),
            ("Server private key", server_keyfile),
            ("Root CA certificate", ca_certfile),
        ]
        if not path.is_file()
    ]
    if missing:
        missing_str = ", ".join(f"{label} ({path})" for label, path in missing)
        report.add(
            category,
            "Server TLS certificates & private key",
            "FAIL",
            "Readable server.crt, server.key, and CA certificate files",
            f"Missing required TLS file(s): {missing_str}",
            "Generate server certificates with `./scripts/generate_certificates.sh --server-ip <IP>` "
            f"(or set `use_tls = false` in `{config_display}` for local-only testing).",
        )
        return

    try:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(server_certfile), keyfile=str(server_keyfile))
        ctx.load_verify_locations(cafile=str(ca_certfile))
        report.add(
            category,
            "Server TLS certificates & private key",
            "PASS",
            "Valid matching server certificate, private key, and Root CA certificate",
            f"Loaded & verified matching cert/key pair ({server_certfile.name}, {server_keyfile.name}) and CA ({ca_certfile.name})",
        )
    except Exception as exc:
        report.add(
            category,
            "Server TLS certificates & private key",
            "FAIL",
            "Valid matching server certificate, private key, and Root CA certificate",
            f"TLS certificate validation failed: {exc}",
            "Regenerate matching certificates with `./scripts/generate_certificates.sh --server-ip <IP>`.",
        )


def check_network_and_tls_client(
    report: ReadinessReport,
    host: str,
    port: int,
    port_label: str,
    use_tls: bool,
    ca_cert_path: Path,
    timeout: float,
    config_display: str,
    category_net: str = "3. Network to Central Server",
    category_tls: str = "4. Security & TLS",
) -> tuple[bool, bool]:
    """Check host resolution, TCP connectivity, and TLS/ALPN handshake."""
    local_target = is_loopback_host(host)

    # 1. Resolve host
    try:
        resolved_ip = socket.gethostbyname(host)
        report.add(
            category_net,
            f"Resolve central server address ({host})",
            "PASS",
            f"DNS or IP resolution for {host}",
            f"Resolved to {resolved_ip}" if resolved_ip != host else f"Resolved {host}",
        )
    except socket.gaierror as exc:
        report.add(
            category_net,
            f"Resolve central server address ({host})",
            "FAIL",
            f"DNS or IP resolution for {host}",
            f"DNS resolution failed: {exc}",
            f"Check `superlink_address` in `{config_display}` or pass `--superlink <IP:PORT>`.",
        )
        return False, False

    # 2. TCP connectivity
    tcp_connected = False
    path_open_refused = False
    start = time.monotonic()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        err_code = sock.connect_ex((resolved_ip, port))
        elapsed_ms = (time.monotonic() - start) * 1000.0
        if err_code == 0:
            tcp_connected = True
            report.add(
                category_net,
                f"Reach {port_label} ({host}:{port})",
                "PASS",
                f"TCP port {port} reachable on {host}",
                f"TCP connected to {host}:{port} in {elapsed_ms:.1f} ms",
            )
        elif err_code == errno.ECONNREFUSED:
            path_open_refused = True
            start_hint = f"`./scripts/run_superlink.sh --config {config_display}`"
            report.add(
                category_net,
                f"Reach {port_label} ({host}:{port})",
                "WARN",
                f"TCP port {port} reachable and SuperLink listening",
                f"Connection refused by {host}:{port} ({elapsed_ms:.1f} ms) — network path is open, but SuperLink is not listening yet",
                f"Start SuperLink on the central server with {start_hint}, then re-run `--dry-run`.",
            )
        else:
            err_msg = os.strerror(err_code) if err_code else "timed out"
            if local_target:
                remediation = f"Start SuperLink locally with `./scripts/run_superlink.sh --config {config_display}`."
            else:
                remediation = (
                    f"Allow outbound TCP port {port} to {host} (and inbound TCP {port} on the central server), "
                    f"or open an SSH tunnel (`ssh -f -N -L 19092:127.0.0.1:{port} <user>@{host}`) "
                    "and re-run with `--superlink 127.0.0.1:19092`."
                )
            report.add(
                category_net,
                f"Reach {port_label} ({host}:{port})",
                "FAIL",
                f"Outbound TCP port {port} open to {host}",
                f"Cannot connect to {host}:{port} after {elapsed_ms:.0f} ms ({err_msg})",
                remediation,
            )
    except socket.timeout:
        remediation = (
            f"Start SuperLink locally with `./scripts/run_superlink.sh --config {config_display}`."
            if local_target
            else (
                f"Allow outbound TCP port {port} to {host} (and inbound TCP {port} on the central server), "
                f"or open an SSH tunnel (`ssh -f -N -L 19092:127.0.0.1:{port} <user>@{host}`) "
                "and re-run with `--superlink 127.0.0.1:19092`."
            )
        )
        report.add(
            category_net,
            f"Reach {port_label} ({host}:{port})",
            "FAIL",
            f"Outbound TCP port {port} open to {host}",
            f"Timed out after {timeout:.1f}s — a firewall is likely dropping packets to {host}:{port}",
            remediation,
        )
    finally:
        sock.close()

    # 3. TLS / plaintext handling
    if not use_tls:
        report.site_inventory["tls"] = "DISABLED (plaintext mode — local testing only)"
        report.add(
            category_tls,
            "TLS encryption (use_tls = false)",
            "WARN",
            "TLS 1.3 enabled for multi-machine deployments",
            "TLS IS DISABLED — traffic to SuperLink will be sent in unencrypted plaintext!",
            "Use plaintext mode ONLY for local testing. Set `use_tls = true` in your config for distributed runs.",
        )
        return tcp_connected, path_open_refused

    if not ca_cert_path.is_file():
        report.site_inventory["tls"] = f"MISSING CA ({ca_cert_path})"
        report.add(
            category_tls,
            "Root CA certificate file",
            "FAIL",
            f"Readable Root CA certificate at {ca_cert_path}",
            f"Certificate file not found: {ca_cert_path}",
            f"Copy the central server's public Root CA certificate to `{ca_cert_path}` or pass `--root-certificates <PATH>`.",
        )
        return False, path_open_refused

    report.site_inventory["tls"] = f"Enabled (CA={ca_cert_path})"
    report.add(
        category_tls,
        "Root CA certificate file",
        "PASS",
        f"Readable Root CA certificate at {ca_cert_path}",
        f"Found {ca_cert_path}",
    )

    if not tcp_connected:
        report.add(
            category_tls,
            f"TLS 1.3 / SAN & gRPC (h2) handshake ({host}:{port})",
            "WARN" if path_open_refused else "FAIL",
            f"Valid TLS certificate signed by {ca_cert_path.name} with SAN matching {host}",
            "Skipped because SuperLink TCP port is not reachable yet",
            "Resolve the TCP connectivity step above, then re-run `--dry-run` to verify TLS.",
        )
        return False, path_open_refused

    try:
        ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(ca_cert_path))
        ctx.set_alpn_protocols(["h2"])
        with socket.create_connection((resolved_ip, port), timeout=timeout) as raw_sock:
            with ctx.wrap_socket(raw_sock, server_hostname=host) as tls_sock:
                proto = tls_sock.version()
                alpn = tls_sock.selected_alpn_protocol()
                cert = tls_sock.getpeercert()
                sans = [f"{k}:{v}" for k, v in cert.get("subjectAltName", ())] if cert else []
                report.add(
                    category_tls,
                    f"TLS / SAN & gRPC (h2) handshake ({host}:{port})",
                    "PASS",
                    f"TLS certificate signed by {ca_cert_path.name} with SAN matching {host} and ALPN 'h2'",
                    f"Verified {proto} (ALPN={alpn!r}, SANs={', '.join(sans) or 'present'})",
                )
                return True, False
    except ssl.SSLCertVerificationError as exc:
        report.add(
            category_tls,
            f"TLS / SAN & gRPC (h2) handshake ({host}:{port})",
            "FAIL",
            f"TLS certificate signed by {ca_cert_path.name} with SAN matching {host}",
            f"TLS certificate verification failed: {exc.verify_message} (code {exc.verify_code})",
            f"Verify `{ca_cert_path}` matches the central server CA and that the server certificate SAN includes `{host}`.",
        )
        return False, False
    except Exception as exc:
        report.add(
            category_tls,
            f"TLS / SAN & gRPC (h2) handshake ({host}:{port})",
            "FAIL",
            f"TLS certificate signed by {ca_cert_path.name} with SAN matching {host}",
            f"TLS handshake error: {exc}",
            "Verify SuperLink is running with TLS enabled (matching `use_tls = true`).",
        )
        return False, False


def print_report(report: ReadinessReport, launch_cmd: list[str]) -> None:
    """Print checklist report, status summary, and remediation steps."""
    bar = "=" * 78
    thin = "-" * 78
    boxes = {"PASS": "[x]", "WARN": "[!]", "FAIL": "[ ]"}

    role_titles = {
        "server": "Central Server (SuperLink)",
        "client": "Client Site (SuperNode)",
        "submit": "Run Submission (flwr run)",
    }

    print(bar)
    print(f"Bloomspace-PCA Pre-Flight Readiness Checklist — {role_titles.get(report.role, report.role)}")
    print(bar)

    if not report.tls_enabled:
        print("!! WARNING: TLS IS DISABLED (PLAINTEXT MODE) !!")
        print("!! All network traffic is UNENCRYPTED. Use ONLY for local testing. !!")
        print(thin)

    print("WHAT THIS SITE HAS:")
    print(f"  - Hostname / Local IPs : {report.hostname} ({', '.join(report.local_ips)})")
    print(f"  - Config File          : {report.config_file}")
    print(f"  - Mode / TLS           : {'Local' if report.is_local_mode else 'Distributed'} | TLS={'enabled' if report.tls_enabled else 'DISABLED (plaintext)'}")
    print(f"  - Target / Endpoint    : {report.target_address}")
    for key, label in [
        ("python", "Python"),
        ("flower", "Flower"),
        ("dataset", "Local Dataset"),
        ("output_dir", "Output Directory"),
        ("tls", "TLS Config"),
    ]:
        if key in report.site_inventory:
            print(f"  - {label:20s} : {report.site_inventory[key]}")

    print(thin)
    print("READINESS CHECKLIST ([x] Passed  [!] Warning  [ ] Failed):")

    current_cat = None
    for item in report.checks:
        if item.category != current_cat:
            current_cat = item.category
            print(f"\n  {current_cat}")
        box = boxes.get(item.status, "[?]")
        print(f"    {box} {item.name}")
        print(f"        Required: {item.required}")
        print(f"        Found:    {item.detail}")

    passed = sum(1 for c in report.checks if c.status == "PASS")
    failures = [c for c in report.checks if c.status == "FAIL"]
    warnings = [c for c in report.checks if c.status == "WARN"]
    total = len(report.checks)

    print(f"\n{thin}")
    if report.overall_status == "READY":
        warn_suffix = f", {len(warnings)} warning(s)" if warnings else ""
        print(f"OVERALL STATUS: READY ({passed}/{total} checks passed{warn_suffix})")
        print("This machine meets all requirements for the selected config.")
    elif report.overall_status == "WAITING_FOR_SUPERLINK":
        print(
            f"OVERALL STATUS: NETWORK OPEN — WAITING FOR CENTRAL SERVER "
            f"({passed}/{total} passed, {len(warnings)} warning(s))"
        )
        print("This site can reach the central server, but SuperLink is not listening yet.")
    else:
        print(
            f"OVERALL STATUS: NOT READY "
            f"({passed}/{total} passed, {len(failures)} failing, {len(warnings)} warning(s))"
        )
        print("Failing items:")
        for item in failures:
            print(f"  - {item.name}: {item.detail}")

    print(thin)
    print("HOW TO PROGRESS:")
    if report.overall_status == "READY":
        print("  Run the same command without `--dry-run` to launch:")
        print(f"    {' '.join(shlex.quote(arg) for arg in launch_cmd)}")
    else:
        action_items = [c for c in report.checks if c.remediation and c.status in ("FAIL", "WARN")]
        for idx, item in enumerate(action_items, start=1):
            tag = "FIX REQUIRED" if item.status == "FAIL" else "CHECK / NEXT"
            print(f"  {idx}. [{tag}] {item.name}")
            print(f"      {item.remediation}")
        print("\n  After applying the steps above, re-run with `--dry-run` until OVERALL STATUS is READY.")
    print(bar)


def main() -> int:
    """CLI entry point for pre-flight checks for server, client, and submit roles."""
    parser = argparse.ArgumentParser(
        description="Config-aware pre-flight readiness checklist for Bloomspace-PCA."
    )
    parser.add_argument("--role", choices=("server", "client", "submit"), required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)

    # Server options
    parser.add_argument("--fleet-host", default=None)
    parser.add_argument("--fleet-port", type=int, default=None)
    parser.add_argument("--control-host", default=None)
    parser.add_argument("--control-port", type=int, default=None)
    parser.add_argument("--ssl-certfile", type=Path, default=None)
    parser.add_argument("--ssl-keyfile", type=Path, default=None)
    parser.add_argument("--ssl-ca-certfile", type=Path, default=None)

    # Client / submit options
    parser.add_argument("--superlink", default=None)
    parser.add_argument("--partition-id", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--data-file", default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "FedPCA" / "output_dir")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--root-certificates", type=Path, default=None)

    # TLS override & behavior flags
    tls_group = parser.add_mutually_exclusive_group()
    tls_group.add_argument("--tls", dest="tls_override", action="store_true", default=None)
    tls_group.add_argument("--no-tls", "--insecure", dest="tls_override", action="store_false")
    parser.add_argument("--timeout", type=float, default=4.0)
    parser.add_argument("--allow-superlink-offline", action="store_true")
    parser.add_argument("--json", action="store_true")

    args = parser.parse_args()
    resolved_cfg_path, cfg = load_deployment_config(args.config)
    use_tls = bool(cfg["use_tls"]) if args.tls_override is None else bool(args.tls_override)

    try:
        config_display = str(resolved_cfg_path.relative_to(REPO_ROOT))
    except ValueError:
        config_display = str(resolved_cfg_path)

    launch_cmd: list[str] = []

    if args.role == "server":
        fleet_host = args.fleet_host or str(cfg.get("fleet_bind_host", "127.0.0.1"))
        fleet_port = args.fleet_port if args.fleet_port is not None else int(cfg.get("fleet_bind_port", 9092))
        control_host = args.control_host or str(cfg.get("control_bind_host", "127.0.0.1"))
        control_port = args.control_port if args.control_port is not None else int(cfg.get("control_bind_port", 9093))

        cert_file = args.ssl_certfile or Path(resolve_repo_path(cfg.get("server_certfile", "certificates/server.crt")))
        key_file = args.ssl_keyfile or Path(resolve_repo_path(cfg.get("server_keyfile", "certificates/server.key")))
        ca_file = args.ssl_ca_certfile or Path(resolve_repo_path(cfg.get("root_certificates", "certificates/ca.crt")))

        is_local = is_loopback_host(fleet_host)
        report = ReadinessReport(
            role="server",
            hostname=socket.gethostname(),
            local_ips=get_local_ips(),
            config_file=config_display,
            target_address=f"Fleet {fleet_host}:{fleet_port} | Control {control_host}:{control_port}",
            tls_enabled=use_tls,
            is_local_mode=is_local,
            overall_status="NOT_READY",
        )
        check_python_and_flower(report, REPO_ROOT, ["flower-superlink", "flower-superexec"])
        check_local_port_free(
            report, fleet_host, fleet_port,
            label="Fleet API bind port",
            purpose=f"TCP port {fleet_port} free for incoming SuperNode connections",
            remediation=f"Stop existing SuperLink (`pkill -f '[f]lower-super'`) or pass `--fleet-port <PORT>`.",
            fail_if_busy=True,
        )
        check_local_port_free(
            report, control_host, control_port,
            label="Control API bind port",
            purpose=f"TCP port {control_port} free for `flwr run` submissions",
            remediation=f"Stop existing SuperLink (`pkill -f '[f]lower-super'`) or pass `--control-port <PORT>`.",
            fail_if_busy=True,
        )
        if not is_local:
            check_clock_sync(report)
        check_server_tls(report, use_tls, cert_file, key_file, ca_file, config_display)
        if not is_local:
            report.add(
                "3. Firewall Reminder",
                f"Inbound TCP port {fleet_port}",
                "PASS",
                f"Inbound TCP {fleet_port} allowed from partner client IPs",
                f"SuperLink will listen on {fleet_host}:{fleet_port} (ensure firewall allows partner client IPs on TCP {fleet_port})",
            )
        has_fail = any(c.status == "FAIL" for c in report.checks)
        report.overall_status = "NOT_READY" if has_fail else "READY"
        launch_cmd = ["./scripts/run_superlink.sh", "--config", config_display]
        if not use_tls and bool(cfg["use_tls"]):
            launch_cmd.append("--no-tls")

    elif args.role == "client":
        superlink_addr = args.superlink or str(cfg.get("superlink_address", "127.0.0.1:9092"))
        superlink_host, fleet_port = parse_host_port(superlink_addr, default_port=9092)
        clientapp_port = args.port if args.port is not None else (9094 + args.partition_id)
        ca_cert_path = (
            args.root_certificates.resolve()
            if args.root_certificates is not None
            else Path(resolve_repo_path(cfg.get("root_certificates", "certificates/ca.crt")))
        )
        is_local = is_loopback_host(superlink_host)
        report = ReadinessReport(
            role="client",
            hostname=socket.gethostname(),
            local_ips=get_local_ips(),
            config_file=config_display,
            target_address=f"{superlink_host}:{fleet_port}",
            tls_enabled=use_tls,
            is_local_mode=is_local,
            overall_status="NOT_READY",
        )
        check_python_and_flower(report, REPO_ROOT, ["flower-supernode", "flower-superexec"])
        check_local_port_free(
            report, args.host, clientapp_port,
            label="Local SuperNode Runtime API port",
            purpose=f"Localhost port {clientapp_port} free for internal SuperNode <-> SuperExec traffic",
            remediation=f"Stop existing SuperNode or pass `--port <FREE_PORT>`.",
            fail_if_busy=False,
        )
        if not is_local:
            check_clock_sync(report)
        check_data_and_output(report, args.partition_id, args.data_dir, args.data_file, args.output_dir)
        handshake_ok, path_open_refused = check_network_and_tls_client(
            report,
            host=superlink_host,
            port=fleet_port,
            port_label="SuperLink Fleet API",
            use_tls=use_tls,
            ca_cert_path=ca_cert_path,
            timeout=args.timeout,
            config_display=config_display,
        )
        has_fail = any(c.status == "FAIL" for c in report.checks)
        if not has_fail and handshake_ok:
            report.overall_status = "READY"
        elif not has_fail and path_open_refused:
            report.overall_status = "WAITING_FOR_SUPERLINK"
        else:
            report.overall_status = "NOT_READY"

        launch_cmd = [
            "./scripts/run_supernode.sh",
            "--config", config_display,
            "--partition-id", str(args.partition_id),
            "--data-dir", str(args.data_dir),
        ]
        if args.data_file:
            launch_cmd.extend(["--data-file", args.data_file])
        launch_cmd.extend(["--output-dir", str(args.output_dir)])
        if args.superlink:
            launch_cmd.extend(["--superlink", args.superlink])
        if not use_tls and bool(cfg["use_tls"]):
            launch_cmd.append("--no-tls")

    else:  # submit
        control_addr = args.superlink or str(cfg.get("control_address", "127.0.0.1:9093"))
        control_host, control_port = parse_host_port(control_addr, default_port=9093)
        ca_cert_path = (
            args.root_certificates.resolve()
            if args.root_certificates is not None
            else Path(resolve_repo_path(cfg.get("root_certificates", "certificates/ca.crt")))
        )
        is_local = is_loopback_host(control_host)
        report = ReadinessReport(
            role="submit",
            hostname=socket.gethostname(),
            local_ips=get_local_ips(),
            config_file=config_display,
            target_address=f"{control_host}:{control_port}",
            tls_enabled=use_tls,
            is_local_mode=is_local,
            overall_status="NOT_READY",
        )
        check_python_and_flower(report, REPO_ROOT, ["flwr"])
        handshake_ok, path_open_refused = check_network_and_tls_client(
            report,
            host=control_host,
            port=control_port,
            port_label="SuperLink Control API",
            use_tls=use_tls,
            ca_cert_path=ca_cert_path,
            timeout=args.timeout,
            config_display=config_display,
            category_net="2. Network to SuperLink Control API",
            category_tls="3. Security & TLS",
        )
        has_fail = any(c.status == "FAIL" for c in report.checks)
        if not has_fail and handshake_ok:
            report.overall_status = "READY"
        elif not has_fail and path_open_refused:
            report.overall_status = "WAITING_FOR_SUPERLINK"
        else:
            report.overall_status = "NOT_READY"
        launch_cmd = ["./scripts/run_federated.sh", "--config", config_display]
        if not use_tls and bool(cfg["use_tls"]):
            launch_cmd.append("--no-tls")

    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        print_report(report, launch_cmd)

    if report.overall_status == "READY":
        return 0
    if report.overall_status == "WAITING_FOR_SUPERLINK" and args.allow_superlink_offline:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
