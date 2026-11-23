#!/usr/bin/env python3
"""Pre-flight network, TLS, and node readiness checklist for Flower Federated PCA sites."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import errno
import gzip
import json
import os
from pathlib import Path
import platform
import socket
import ssl
import subprocess
import sys
import time
from typing import Optional

from deployment_config import (
    DEFAULT_CONFIG_PATH,
    REPO_ROOT,
    load_deployment_profile,
    resolve_repo_path,
)

DEFAULT_DATASETS = [
    "testData_1transposed.tsv.gz",
    "testData_2transposed.tsv.gz",
    "testData_3transposed.tsv.gz",
    "testData_4transposed.tsv.gz",
]


@dataclass
class CheckItem:
    """Result of a single pre-flight checklist item."""

    category: str
    name: str
    status: str  # "PASS", "WARN", "FAIL"
    required: str
    detail: str
    remediation: Optional[str] = None


@dataclass
class ReadinessReport:
    """Aggregated pre-flight readiness checklist report for a client node."""

    hostname: str
    local_ips: list[str]
    profile: str
    partition_id: int
    superlink_target: str
    tls_enabled: bool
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


def check_local_environment(
    report: ReadinessReport,
    repo_root: Path,
    clientapp_host: str,
    clientapp_port: int,
) -> None:
    """Verify Python runtime, Flower virtual environment binaries, and local Runtime API port."""
    py_ver = platform.python_version()
    report.site_inventory["python"] = f"Python {py_ver} ({sys.executable})"
    report.add(
        "1. Local Software & Port",
        "Python runtime",
        "PASS",
        required="Python 3.11+ available to run diagnostic and deployment scripts",
        detail=f"Python {py_ver} at {sys.executable}",
    )

    venv_dir = repo_root / ".venv"
    supernode_bin = venv_dir / "bin" / "flower-supernode"
    superexec_bin = venv_dir / "bin" / "flower-superexec"
    flwr_bin = venv_dir / "bin" / "flwr"

    if supernode_bin.is_file() and os.access(supernode_bin, os.X_OK) and superexec_bin.is_file():
        flwr_ver = "installed"
        if flwr_bin.is_file():
            try:
                flwr_ver = (
                    subprocess.check_output(
                        [str(flwr_bin), "--version"],
                        text=True,
                        stderr=subprocess.DEVNULL,
                        timeout=15,
                    )
                    .strip()
                    .replace("\n", " ")
                )
            except Exception:
                pass
        report.site_inventory["flower"] = f"{flwr_ver} ({supernode_bin})"
        report.add(
            "1. Local Software & Port",
            "Flower SuperNode virtual environment",
            "PASS",
            required=".venv containing executable flower-supernode and flower-superexec binaries",
            detail=f"{flwr_ver} found at {supernode_bin}",
        )
    else:
        report.site_inventory["flower"] = "NOT INSTALLED (.venv missing)"
        report.add(
            "1. Local Software & Port",
            "Flower SuperNode virtual environment",
            "FAIL",
            required=".venv containing executable flower-supernode and flower-superexec binaries",
            detail=f"Missing {supernode_bin} or {superexec_bin}",
            remediation=f"Install dependencies with uv:\n      cd {repo_root} && uv sync --frozen --python 3.13",
        )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((clientapp_host, clientapp_port))
            report.add(
                "1. Local Software & Port",
                f"Local SuperNode Runtime API port ({clientapp_host}:{clientapp_port})",
                "PASS",
                required=f"Localhost port {clientapp_port} free for internal SuperNode <-> SuperExec traffic",
                detail=f"Port {clientapp_port} is free",
            )
        except OSError as exc:
            report.add(
                "1. Local Software & Port",
                f"Local SuperNode Runtime API port ({clientapp_host}:{clientapp_port})",
                "WARN",
                required=f"Localhost port {clientapp_port} free for internal SuperNode <-> SuperExec traffic",
                detail=f"Port {clientapp_port} is already in use ({exc}) — an existing SuperNode may still be running",
                remediation=(
                    "Stop any stale SuperNode (`pkill -f \"[f]lower-super\"`) or select another port with `--port <PORT>`."
                ),
            )


def check_data_and_output(
    report: ReadinessReport,
    partition_id: int,
    data_dir: Path,
    data_file: Optional[str],
    output_dir: Path,
) -> Optional[Path]:
    """Verify local genotype dataset readability/dimensions and output directory write access."""
    if data_file:
        candidate = Path(data_file)
        dataset_path = candidate if candidate.is_absolute() or candidate.exists() else data_dir / candidate
    elif data_dir.is_file():
        dataset_path = data_dir
    elif 0 <= partition_id < len(DEFAULT_DATASETS):
        dataset_path = data_dir / DEFAULT_DATASETS[partition_id]
    else:
        report.site_inventory["dataset"] = "NOT CONFIGURED"
        report.add(
            "2. Local Dataset & Storage",
            "Genotype dataset file",
            "FAIL",
            required="Readable tab-delimited .tsv or .tsv.gz file (features x samples)",
            detail=f"partition-id={partition_id} has no default filename and --data-file was not provided",
            remediation="Pass `--data-file <FILENAME>` (and `--data-dir <DIR>`).",
        )
        dataset_path = None

    if dataset_path is not None:
        if not dataset_path.is_file():
            report.site_inventory["dataset"] = f"MISSING ({dataset_path})"
            report.add(
                "2. Local Dataset & Storage",
                "Genotype dataset file",
                "FAIL",
                required="Readable tab-delimited .tsv or .tsv.gz file (features x samples)",
                detail=f"File does not exist: {dataset_path}",
                remediation=f"Place the site cohort dataset at {dataset_path} or specify `--data-dir` / `--data-file`.",
            )
        else:
            try:
                opener = gzip.open if str(dataset_path).endswith(".gz") else open
                with opener(dataset_path, "rt", encoding="utf-8") as handle:
                    _ = handle.readline().rstrip("\n")
                    first_row = handle.readline().rstrip("\n")
                row_cols = first_row.split("\t") if first_row else []
                n_samples = max(0, len(row_cols) - 1)
                size_mb = dataset_path.stat().st_size / (1024 * 1024)
                if n_samples >= 1 and first_row:
                    report.site_inventory["dataset"] = f"{dataset_path} ({size_mb:.2f} MB, {n_samples} samples)"
                    report.add(
                        "2. Local Dataset & Storage",
                        "Genotype dataset file",
                        "PASS",
                        required="Readable tab-delimited .tsv or .tsv.gz file (features x samples)",
                        detail=f"Found {dataset_path} ({size_mb:.2f} MB, {n_samples} samples detected)",
                    )
                else:
                    report.site_inventory["dataset"] = f"INVALID FORMAT ({dataset_path})"
                    report.add(
                        "2. Local Dataset & Storage",
                        "Genotype dataset file",
                        "FAIL",
                        required="Readable tab-delimited .tsv or .tsv.gz file (features x samples)",
                        detail=f"{dataset_path} is empty or not tab-delimited",
                        remediation="Verify the dataset is tab-delimited with feature IDs in column 1 and sample columns after it.",
                    )
            except Exception as exc:
                report.site_inventory["dataset"] = f"UNREADABLE ({dataset_path})"
                report.add(
                    "2. Local Dataset & Storage",
                    "Genotype dataset file",
                    "FAIL",
                    required="Readable tab-delimited .tsv or .tsv.gz file (features x samples)",
                    detail=f"Failed reading {dataset_path}: {exc}",
                    remediation=f"Check file permissions and gzip integrity of {dataset_path}.",
                )

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        probe_file = output_dir / f".write_probe_{os.getpid()}"
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink()
        report.site_inventory["output_dir"] = str(output_dir / f"client_{partition_id}")
        report.add(
            "2. Local Dataset & Storage",
            "Output directory write access",
            "PASS",
            required="Writable output directory for local PCs and intermediate client state",
            detail=f"Writable at {output_dir} (writes results to client_{partition_id}/)",
        )
    except Exception as exc:
        report.site_inventory["output_dir"] = f"NOT WRITABLE ({output_dir})"
        report.add(
            "2. Local Dataset & Storage",
            "Output directory write access",
            "FAIL",
            required="Writable output directory for local PCs and intermediate client state",
            detail=f"Cannot write to {output_dir}: {exc}",
            remediation=f"Fix permissions on {output_dir} or specify a writable `--output-dir <PATH>`.",
        )

    return dataset_path


def probe_tcp_port(host: str, port: int, timeout: float) -> tuple[str, Optional[float], Optional[int], str]:
    """Attempt a TCP connection and classify into ('OPEN', 'REFUSED', 'FILTERED', 'DNS_FAIL')."""
    try:
        addr_info = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        return "DNS_FAIL", None, None, f"Could not resolve hostname {host!r} ({exc})"

    target_sockaddr = addr_info[0][4]
    family = addr_info[0][0]
    t0 = time.monotonic()
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        err = sock.connect_ex(target_sockaddr)
        elapsed_ms = (time.monotonic() - t0) * 1000.0

    if err == 0:
        return "OPEN", elapsed_ms, 0, f"TCP connected to {target_sockaddr[0]}:{port} in {elapsed_ms:.1f} ms"
    if err == errno.ECONNREFUSED:
        return (
            "REFUSED",
            elapsed_ms,
            err,
            f"Connection refused by {target_sockaddr[0]}:{port} ({elapsed_ms:.1f} ms) — network & firewall are OPEN, "
            f"but SuperLink is not listening yet",
        )
    if err in (errno.EAGAIN, errno.EWOULDBLOCK, errno.ETIMEDOUT):
        return (
            "FILTERED",
            elapsed_ms,
            err,
            f"Connection to {target_sockaddr[0]}:{port} timed out after {elapsed_ms:.0f} ms "
            f"(port {port} is likely blocked by a firewall or security group)",
        )
    err_name = errno.errorcode.get(err, str(err))
    return (
        "FILTERED",
        elapsed_ms,
        err,
        f"Connection to {target_sockaddr[0]}:{port} failed ({err_name}: {os.strerror(err)} after {elapsed_ms:.0f} ms)",
    )


def check_network_and_tls(
    report: ReadinessReport,
    superlink_host: str,
    fleet_port: int,
    control_port: Optional[int],
    ca_cert_path: Path,
    insecure: bool,
    timeout: float,
    profile_name: str,
    lan_address: str,
    ssh_tunnel_host: str,
    ssh_tunnel_port: int,
) -> tuple[bool, bool]:
    """Check DNS, TCP reachability to SuperLink Fleet/Control ports, and TLS/SAN handshake."""
    state, _, _, detail = probe_tcp_port(superlink_host, fleet_port, timeout=timeout)
    fleet_tcp_open = False
    fleet_path_open_refused = False

    if state == "DNS_FAIL":
        report.add(
            "3. Network to Central Server",
            f"Resolve central server address ({superlink_host})",
            "FAIL",
            required=f"DNS or IP resolution for {superlink_host}",
            detail=detail,
            remediation=(
                f"Verify `superlink_fleet_address` in `config/deployments.toml` (profile `{profile_name}`) "
                f"or pass `--superlink <IP>:{fleet_port}`."
            ),
        )
        return False, False

    report.add(
        "3. Network to Central Server",
        f"Resolve central server address ({superlink_host})",
        "PASS",
        required=f"DNS or IP resolution for {superlink_host}",
        detail=f"Resolved {superlink_host}",
    )

    if state == "OPEN":
        fleet_tcp_open = True
        report.add(
            "3. Network to Central Server",
            f"Reach SuperLink Fleet API ({superlink_host}:{fleet_port})",
            "PASS",
            required=f"Outbound TCP port {fleet_port} open from this client to the central SuperLink",
            detail=detail,
        )
    elif state == "REFUSED":
        fleet_path_open_refused = True
        report.add(
            "3. Network to Central Server",
            f"Reach SuperLink Fleet API ({superlink_host}:{fleet_port})",
            "WARN",
            required=f"Outbound TCP port {fleet_port} open and SuperLink listening",
            detail=detail,
            remediation=(
                f"On the central server, start SuperLink with:\n"
                f"      `./scripts/run_superlink.sh --profile {profile_name}`"
            ),
        )
    else:
        remediation_lines = [
            f"Option A (Direct firewall): On the central server, allow inbound TCP port {fleet_port} from this site's IP "
            f"(and ensure this site allows outbound TCP {fleet_port}).",
        ]
        if lan_address:
            remediation_lines.append(
                f"Option B (Same cloud LAN): Re-run with `--profile {profile_name} --use-lan` (targets `{lan_address}`)."
            )
        tunnel_target = ssh_tunnel_host or "<user>@<central-server>"
        remediation_lines.append(
            f"Option C (SSH tunnel fallback): Open a tunnel and re-run against localhost:\n"
            f"      `ssh -f -N -L {ssh_tunnel_port}:127.0.0.1:{fleet_port} {tunnel_target}`\n"
            f"      `./scripts/check_network.sh --profile {profile_name} --superlink 127.0.0.1:{ssh_tunnel_port} ...`"
        )
        report.add(
            "3. Network to Central Server",
            f"Reach SuperLink Fleet API ({superlink_host}:{fleet_port})",
            "FAIL",
            required=f"Outbound TCP port {fleet_port} open from this client to the central SuperLink",
            detail=detail,
            remediation="\n      ".join(remediation_lines),
        )

    if control_port is not None:
        c_state, _, _, c_detail = probe_tcp_port(superlink_host, control_port, timeout=timeout)
        if c_state == "OPEN":
            report.add(
                "3. Network to Central Server",
                f"Reach SuperLink Control API ({superlink_host}:{control_port})",
                "PASS",
                required=f"TCP port {control_port} open (only required on the operator machine submitting jobs)",
                detail=c_detail,
            )
        else:
            report.add(
                "3. Network to Central Server",
                f"Reach SuperLink Control API ({superlink_host}:{control_port})",
                "WARN",
                required=f"TCP port {control_port} open (only required on the operator machine submitting jobs)",
                detail=c_detail,
                remediation=(
                    f"Only needed if running `run_federated.sh` from this host; start SuperLink with "
                    f"`--control-host 0.0.0.0 --control-port {control_port}` and open TCP {control_port} if required."
                ),
            )

    if insecure:
        report.site_inventory["ca_cert"] = "DISABLED (--insecure)"
        report.add(
            "4. Security & TLS",
            "TLS encryption & certificate verification",
            "WARN",
            required="TLS 1.2/1.3 enabled with matching Root CA certificate (recommended for multi-machine runs)",
            detail="Disabled via --insecure (plaintext mode; only use for local testing)",
        )
        return fleet_tcp_open, fleet_path_open_refused

    if not ca_cert_path.is_file():
        report.site_inventory["ca_cert"] = f"MISSING ({ca_cert_path})"
        report.add(
            "4. Security & TLS",
            "Root CA certificate file",
            "FAIL",
            required=f"Valid Root CA public certificate at {ca_cert_path}",
            detail=f"Certificate file not found: {ca_cert_path}",
            remediation=(
                f"Ensure you pulled the latest repository (`git pull`) for `certificates/goe-ca.crt`, "
                f"or copy `ca.crt` from the central server to `{ca_cert_path}`."
            ),
        )
        return False, fleet_path_open_refused

    report.site_inventory["ca_cert"] = str(ca_cert_path)
    report.add(
        "4. Security & TLS",
        "Root CA certificate file",
        "PASS",
        required=f"Valid Root CA public certificate at {ca_cert_path}",
        detail=f"Found {ca_cert_path}",
    )

    if not fleet_tcp_open:
        report.add(
            "4. Security & TLS",
            f"TLS 1.3 / SAN & gRPC (h2) handshake ({superlink_host}:{fleet_port})",
            "WARN",
            required=f"Valid TLS certificate signed by {ca_cert_path.name} with SAN matching {superlink_host}",
            detail="Skipped because the SuperLink Fleet TCP port is not reachable yet",
            remediation="Resolve the TCP connectivity check above, then re-run `check_network.sh` to verify TLS.",
        )
        return False, fleet_path_open_refused

    try:
        ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(ca_cert_path))
        ctx.set_alpn_protocols(["h2"])
        with socket.create_connection((superlink_host, fleet_port), timeout=timeout) as raw_sock:
            with ctx.wrap_socket(raw_sock, server_hostname=superlink_host) as tls_sock:
                tls_ver = tls_sock.version()
                alpn = tls_sock.selected_alpn_protocol()
                cert = tls_sock.getpeercert()
                sans = [f"{k}:{v}" for k, v in cert.get("subjectAltName", [])] if cert else []
                report.add(
                    "4. Security & TLS",
                    f"TLS / SAN & gRPC (h2) handshake ({superlink_host}:{fleet_port})",
                    "PASS",
                    required=f"TLS certificate signed by {ca_cert_path.name} with SAN matching {superlink_host} and ALPN 'h2'",
                    detail=f"Verified {tls_ver} (ALPN={alpn!r}, SANs={', '.join(sans)})",
                )
                return True, False
    except ssl.SSLCertVerificationError as exc:
        report.add(
            "4. Security & TLS",
            f"TLS / SAN & gRPC (h2) handshake ({superlink_host}:{fleet_port})",
            "FAIL",
            required=f"TLS certificate signed by {ca_cert_path.name} with SAN matching {superlink_host}",
            detail=f"Certificate verification failed: {exc}",
            remediation=(
                f"On the central server, regenerate certificates with `{superlink_host}` in SANs:\n"
                f"      `./scripts/generate_certificates.sh --server-ip {superlink_host}`\n"
                f"      Then update `{ca_cert_path}` on this client machine."
            ),
        )
        return False, False
    except ssl.SSLError as exc:
        if "WRONG_VERSION_NUMBER" in str(exc):
            rem = (
                "The central SuperLink appears to be running with `--insecure` (plaintext) while this client expects TLS. "
                "Restart SuperLink with TLS certificates, or pass `--insecure`."
            )
        else:
            rem = f"Inspect TLS configuration on SuperLink ({superlink_host}:{fleet_port})."
        report.add(
            "4. Security & TLS",
            f"TLS / SAN & gRPC (h2) handshake ({superlink_host}:{fleet_port})",
            "FAIL",
            required="Matching TLS handshake between SuperNode and SuperLink",
            detail=f"TLS handshake error: {exc}",
            remediation=rem,
        )
        return False, False
    except Exception as exc:
        report.add(
            "4. Security & TLS",
            f"TLS / SAN & gRPC (h2) handshake ({superlink_host}:{fleet_port})",
            "FAIL",
            required="Matching TLS handshake between SuperNode and SuperLink",
            detail=f"Handshake failed: {exc}",
            remediation=f"Ensure SuperLink is running and reachable at `{superlink_host}:{fleet_port}`.",
        )
        return False, False


def print_report(
    report: ReadinessReport,
    profile_name: str,
    superlink_addr: str,
    partition_id: int,
    data_dir: Path,
    data_file: Optional[str],
    output_dir: Path,
    ca_cert_path: Path,
    clientapp_port: int,
    insecure: bool,
) -> None:
    """Render a plain-English checklist report showing site inventory, requirements, failures, and next steps."""
    boxes = {"PASS": "[x]", "WARN": "[!]", "FAIL": "[ ]"}
    bar = "=" * 78
    thin = "-" * 78

    print(bar)
    print("Bloomspace-PCA Client Site Pre-Flight & Network Readiness Checklist")
    print(bar)

    print("WHAT THIS SITE HAS:")
    print(f"  - Hostname / Local IPs : {report.hostname} ({', '.join(report.local_ips)})")
    print(f"  - Deployment Profile   : {report.profile}")
    print(f"  - Target Central Server: {report.superlink_target} (TLS={'enabled' if report.tls_enabled else 'disabled'})")
    print(f"  - Partition ID         : {report.partition_id}")
    print(f"  - Python / Flower      : {report.site_inventory.get('python', 'unknown')} | {report.site_inventory.get('flower', 'unknown')}")
    print(f"  - Local Dataset        : {report.site_inventory.get('dataset', 'unknown')}")
    print(f"  - Output Directory     : {report.site_inventory.get('output_dir', 'unknown')}")
    print(f"  - CA Certificate       : {report.site_inventory.get('ca_cert', 'unknown')}")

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
        print(f"OVERALL STATUS: READY ({passed}/{total} checks passed)")
        print("This site meets all local, network, and TLS requirements to join the federation.")
    elif report.overall_status == "WAITING_FOR_SUPERLINK":
        print(f"OVERALL STATUS: NETWORK OPEN — WAITING FOR CENTRAL SERVER ({passed}/{total} passed, {len(warnings)} warning(s))")
        print("This site is properly configured and can reach the central server, but SuperLink is not listening yet.")
    else:
        print(f"OVERALL STATUS: NOT READY ({passed}/{total} passed, {len(failures)} failing, {len(warnings)} warning(s))")
        print("Failing items:")
        for item in failures:
            print(f"  - {item.name}: {item.detail}")

    print(thin)
    print("HOW TO PROGRESS:")
    action_items = [c for c in report.checks if c.remediation and c.status in ("FAIL", "WARN")]
    if report.overall_status == "READY":
        cmd_parts = [
            "./scripts/run_supernode.sh",
            f"--profile {profile_name}",
            f"--superlink {superlink_addr}",
            f"--partition-id {partition_id}",
            f"--data-dir {data_dir}",
        ]
        if data_file:
            cmd_parts.append(f"--data-file {data_file}")
        cmd_parts.append(f"--output-dir {output_dir}")
        cmd_parts.append(f"--port {clientapp_port}")
        if insecure:
            cmd_parts.append("--insecure")
        else:
            cmd_parts.append(f"--root-certificates {ca_cert_path}")
        print("  Start the Flower SuperNode on this machine:")
        print(f"    {' '.join(cmd_parts)}")
    else:
        for idx, item in enumerate(action_items, start=1):
            tag = "FIX REQUIRED" if item.status == "FAIL" else "CHECK / NEXT"
            print(f"  {idx}. [{tag}] {item.name}")
            print(f"      {item.remediation}")
        print("\n  After applying the steps above, re-run this check until OVERALL STATUS is READY.")
    print(bar)


def main() -> int:
    """CLI entry point for pre-flight client readiness checklist."""
    parser = argparse.ArgumentParser(
        description="Verify client site readiness, network reachability, and TLS handshake with Central SuperLink."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(os.environ.get("DEPLOY_CONFIG", str(DEFAULT_CONFIG_PATH))),
        help="Path to deployment profiles TOML file (default: config/deployments.toml).",
    )
    parser.add_argument(
        "--profile",
        default=os.environ.get("DEPLOY_PROFILE", None),
        help="Deployment profile name from config/deployments.toml (e.g. 'local' or 'goe_pilot').",
    )
    parser.add_argument(
        "--use-lan",
        action="store_true",
        help="Use the profile's internal LAN SuperLink address (superlink_lan_address) when available.",
    )
    parser.add_argument(
        "--superlink",
        default=os.environ.get("SUPERLINK_ADDRESS", None),
        help="Override Central SuperLink Fleet API address <HOST:PORT>.",
    )
    parser.add_argument(
        "--control-port",
        type=int,
        default=None,
        help="Optional SuperLink Control API port (e.g. 9093) to probe.",
    )
    parser.add_argument(
        "--partition-id",
        type=int,
        default=int(os.environ.get("PARTITION_ID", "0")),
        help="Client logical partition ID (default: 0).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("DATA_DIR", str(REPO_ROOT / "data"))),
        help="Path to local genotype dataset directory or file.",
    )
    parser.add_argument(
        "--data-file",
        default=os.environ.get("DATA_FILE", None),
        help="Optional explicit dataset filename inside --data-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", str(REPO_ROOT / "FedPCA" / "output_dir"))),
        help="Base output directory for client results.",
    )
    parser.add_argument(
        "--root-certificates",
        type=Path,
        default=None,
        help="Override path to Root CA certificate (default comes from deployment profile).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Local Runtime HTTP API bind host for SuperNode (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Local Runtime HTTP API port for SuperNode (default: 9094 + partition_id).",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Check in plaintext mode without TLS verification.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=4.0,
        help="TCP/TLS socket connection timeout in seconds (default: 4.0).",
    )
    parser.add_argument(
        "--allow-superlink-offline",
        action="store_true",
        help="Exit 0 if local node and network firewall path are ready (ECONNREFUSED) even if SuperLink is offline.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    args = parser.parse_args()
    profile_name, profile = load_deployment_profile(args.profile, args.config)

    if args.superlink:
        superlink_addr = args.superlink
    elif args.use_lan and profile.get("superlink_lan_address"):
        superlink_addr = str(profile["superlink_lan_address"])
    else:
        superlink_addr = str(profile.get("superlink_fleet_address", "127.0.0.1:9092"))

    if args.root_certificates is not None:
        ca_cert_path = args.root_certificates.resolve()
    elif os.environ.get("ROOT_CERTIFICATES"):
        ca_cert_path = Path(os.environ["ROOT_CERTIFICATES"]).resolve()
    else:
        ca_cert_path = Path(resolve_repo_path(profile.get("root_certificates", "certificates/ca.crt")))

    insecure = bool(args.insecure or profile.get("insecure", False))
    superlink_host, fleet_port = parse_host_port(superlink_addr, default_port=9092)
    clientapp_port = args.port if args.port is not None else (9094 + args.partition_id)

    report = ReadinessReport(
        hostname=socket.gethostname(),
        local_ips=get_local_ips(),
        profile=profile_name,
        partition_id=args.partition_id,
        superlink_target=f"{superlink_host}:{fleet_port}",
        tls_enabled=not insecure,
        overall_status="NOT_READY",
    )

    check_local_environment(report, REPO_ROOT, args.host, clientapp_port)
    check_data_and_output(report, args.partition_id, args.data_dir, args.data_file, args.output_dir)
    handshake_ok, path_open_refused = check_network_and_tls(
        report,
        superlink_host=superlink_host,
        fleet_port=fleet_port,
        control_port=args.control_port,
        ca_cert_path=ca_cert_path,
        insecure=insecure,
        timeout=args.timeout,
        profile_name=profile_name,
        lan_address=str(profile.get("superlink_lan_address", "")),
        ssh_tunnel_host=str(profile.get("ssh_tunnel_host", "")),
        ssh_tunnel_port=int(profile.get("ssh_tunnel_local_port", 19092)),
    )

    has_fail = any(c.status == "FAIL" for c in report.checks)
    if not has_fail and handshake_ok:
        report.overall_status = "READY"
    elif not has_fail and path_open_refused:
        report.overall_status = "WAITING_FOR_SUPERLINK"
    else:
        report.overall_status = "NOT_READY"

    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        print_report(
            report,
            profile_name=profile_name,
            superlink_addr=f"{superlink_host}:{fleet_port}",
            partition_id=args.partition_id,
            data_dir=args.data_dir,
            data_file=args.data_file,
            output_dir=args.output_dir,
            ca_cert_path=ca_cert_path,
            clientapp_port=clientapp_port,
            insecure=insecure,
        )

    if report.overall_status == "READY":
        return 0
    if report.overall_status == "WAITING_FOR_SUPERLINK" and args.allow_superlink_offline:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
