#!/usr/bin/env python3
"""Pre-flight network, TLS, and node readiness checker for Flower Federated PCA client sites."""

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

DEFAULT_DATASETS = [
    "testData_1transposed.tsv.gz",
    "testData_2transposed.tsv.gz",
    "testData_3transposed.tsv.gz",
    "testData_4transposed.tsv.gz",
]


@dataclass
class CheckItem:
    """Result of a single pre-flight diagnostic check."""

    category: str
    name: str
    status: str  # "PASS", "WARN", "FAIL"
    detail: str
    remediation: Optional[str] = None


@dataclass
class ReadinessReport:
    """Aggregated pre-flight readiness report for a client node."""

    hostname: str
    local_ips: list[str]
    partition_id: int
    superlink_target: str
    tls_enabled: bool
    overall_status: str  # "READY", "WAITING_FOR_SUPERLINK", "NOT_READY"
    checks: list[CheckItem] = field(default_factory=list)

    def add(
        self,
        category: str,
        name: str,
        status: str,
        detail: str,
        remediation: Optional[str] = None,
    ) -> None:
        """Append a check item to the report."""
        self.checks.append(
            CheckItem(
                category=category,
                name=name,
                status=status,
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
    """Verify Python runtime, virtual environment binaries, and local Runtime API port."""
    py_ver = platform.python_version()
    report.add(
        "Environment",
        "Python runtime",
        "PASS",
        f"Python {py_ver} ({sys.executable})",
    )

    venv_dir = repo_root / ".venv"
    supernode_bin = venv_dir / "bin" / "flower-supernode"
    superexec_bin = venv_dir / "bin" / "flower-superexec"
    flwr_bin = venv_dir / "bin" / "flwr"

    if supernode_bin.is_file() and os.access(supernode_bin, os.X_OK) and superexec_bin.is_file():
        flwr_ver = "unknown"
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
        report.add(
            "Environment",
            "Flower SuperNode binaries",
            "PASS",
            f"Found {supernode_bin} ({flwr_ver})",
        )
    else:
        report.add(
            "Environment",
            "Flower SuperNode binaries",
            "FAIL",
            f"Missing {supernode_bin} or {superexec_bin}",
            remediation=f"cd {repo_root} && uv sync --frozen --python 3.13",
        )

    # Check if local Runtime API port is available
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((clientapp_host, clientapp_port))
            report.add(
                "Environment",
                f"Local Runtime API port ({clientapp_host}:{clientapp_port})",
                "PASS",
                f"Port {clientapp_port} is free for flower-supernode",
            )
        except OSError as exc:
            report.add(
                "Environment",
                f"Local Runtime API port ({clientapp_host}:{clientapp_port})",
                "WARN",
                f"Port {clientapp_port} is already in use ({exc}). A SuperNode may already be running.",
                remediation=(
                    f"Stop existing SuperNode (`pkill -f flower-supernode`) or choose a free port "
                    f"with `--port <PORT>`."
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
        report.add(
            "Data & Storage",
            "Local genotype dataset",
            "FAIL",
            f"partition-id={partition_id} is out of default range (0..{len(DEFAULT_DATASETS)-1}) and no --data-file was provided.",
            remediation="Specify `--data-file <FILENAME>` or a valid `--partition-id` (0..3).",
        )
        dataset_path = None

    if dataset_path is not None:
        if not dataset_path.is_file():
            report.add(
                "Data & Storage",
                "Local genotype dataset",
                "FAIL",
                f"Dataset file not found: {dataset_path}",
                remediation=f"Place the cohort genotype file at {dataset_path} or pass `--data-dir` / `--data-file`.",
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
                    report.add(
                        "Data & Storage",
                        "Local genotype dataset",
                        "PASS",
                        f"{dataset_path} ({size_mb:.2f} MB, {n_samples} sample columns detected)",
                    )
                else:
                    report.add(
                        "Data & Storage",
                        "Local genotype dataset",
                        "FAIL",
                        f"{dataset_path} appears empty or is not tab-delimited.",
                        remediation="Ensure the dataset is a tab-delimited features x samples matrix.",
                    )
            except Exception as exc:
                report.add(
                    "Data & Storage",
                    "Local genotype dataset",
                    "FAIL",
                    f"Failed to read {dataset_path}: {exc}",
                    remediation=f"Check file permissions and compression integrity of {dataset_path}.",
                )

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        probe_file = output_dir / f".write_probe_{os.getpid()}"
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink()
        report.add(
            "Data & Storage",
            "Output directory write access",
            "PASS",
            f"Writable: {output_dir} (client outputs will be saved to {output_dir / f'client_{partition_id}'})",
        )
    except Exception as exc:
        report.add(
            "Data & Storage",
            "Output directory write access",
            "FAIL",
            f"Cannot write to {output_dir}: {exc}",
            remediation=f"Check directory permissions for {output_dir} or specify `--output-dir <WRITABLE_PATH>`.",
        )

    return dataset_path


def probe_tcp_port(host: str, port: int, timeout: float) -> tuple[str, Optional[float], Optional[int], str]:
    """Attempt a TCP connection and classify into ('OPEN', 'REFUSED', 'FILTERED', 'DNS_FAIL')."""
    try:
        addr_info = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        return "DNS_FAIL", None, None, f"DNS resolution failed for {host!r}: {exc}"

    target_sockaddr = addr_info[0][4]
    family = addr_info[0][0]
    t0 = time.monotonic()
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        err = sock.connect_ex(target_sockaddr)
        elapsed_ms = (time.monotonic() - t0) * 1000.0

    if err == 0:
        return "OPEN", elapsed_ms, 0, f"TCP connected to {target_sockaddr[0]}:{port} ({elapsed_ms:.1f} ms)"
    if err == errno.ECONNREFUSED:
        return (
            "REFUSED",
            elapsed_ms,
            err,
            f"Connection refused by {target_sockaddr[0]}:{port} ({elapsed_ms:.1f} ms) — firewall/path is OPEN, "
            f"but flower-superlink is not listening on {host}:{port}",
        )
    if err in (errno.EAGAIN, errno.EWOULDBLOCK, errno.ETIMEDOUT):
        return (
            "FILTERED",
            elapsed_ms,
            err,
            f"Connection to {target_sockaddr[0]}:{port} timed out after {elapsed_ms:.0f} ms (port likely blocked by firewall or security group)",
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
) -> tuple[bool, bool]:
    """Check DNS, TCP reachability to SuperLink Fleet/Control ports, and TLS/SAN handshake."""
    state, _, _, detail = probe_tcp_port(superlink_host, fleet_port, timeout=timeout)
    fleet_tcp_open = False
    fleet_path_open_refused = False

    if state == "DNS_FAIL":
        report.add(
            "Network",
            f"DNS / Host resolution ({superlink_host})",
            "FAIL",
            detail,
            remediation=f"Use the central server's IP address (e.g. `--superlink 192.168.1.210:{fleet_port}`) or add `{superlink_host}` to `/etc/hosts`.",
        )
        return False, False

    report.add(
        "Network",
        f"DNS / Host resolution ({superlink_host})",
        "PASS",
        f"Resolved {superlink_host}",
    )

    if state == "OPEN":
        fleet_tcp_open = True
        report.add(
            "Network",
            f"SuperLink Fleet API TCP ({superlink_host}:{fleet_port})",
            "PASS",
            detail,
        )
    elif state == "REFUSED":
        fleet_path_open_refused = True
        report.add(
            "Network",
            f"SuperLink Fleet API TCP ({superlink_host}:{fleet_port})",
            "WARN",
            detail,
            remediation=(
                f"Start SuperLink on the central server (`goe`): "
                f"`./scripts/run_superlink.sh --fleet-host 0.0.0.0 --fleet-port {fleet_port}`"
            ),
        )
    else:
        report.add(
            "Network",
            f"SuperLink Fleet API TCP ({superlink_host}:{fleet_port})",
            "FAIL",
            detail,
            remediation=(
                f"1) If on the same cloud LAN as `goe`, use `goe`'s internal IP (`--superlink 192.168.1.210:{fleet_port}`) "
                f"and ensure TCP port {fleet_port} is allowed in `ufw`/security groups.\n"
                f"      2) If outside the cloud LAN (behind a perimeter firewall), open an SSH local forward tunnel:\n"
                f"         `ssh -f -N -L 19092:127.0.0.1:{fleet_port} goe` and connect via `--superlink 127.0.0.1:19092`."
            ),
        )

    if control_port is not None:
        c_state, _, _, c_detail = probe_tcp_port(superlink_host, control_port, timeout=timeout)
        if c_state == "OPEN":
            report.add(
                "Network",
                f"SuperLink Control API TCP ({superlink_host}:{control_port})",
                "PASS",
                c_detail,
            )
        elif c_state == "REFUSED":
            report.add(
                "Network",
                f"SuperLink Control API TCP ({superlink_host}:{control_port})",
                "WARN",
                c_detail,
                remediation=f"Ensure `run_superlink.sh` is running with `--control-host 0.0.0.0 --control-port {control_port}` if submitting runs from this host.",
            )
        else:
            report.add(
                "Network",
                f"SuperLink Control API TCP ({superlink_host}:{control_port})",
                "WARN",
                f"{c_detail} (Note: Control port {control_port} is only required on the machine running `run_federated.sh`).",
            )

    # TLS checks
    if insecure:
        report.add(
            "Security / TLS",
            "Transport security mode",
            "WARN",
            "Running in --insecure mode (TLS disabled). Ensure the central SuperLink was also started with --insecure.",
        )
        return fleet_tcp_open, fleet_path_open_refused

    if not ca_cert_path.is_file():
        report.add(
            "Security / TLS",
            "Root CA certificate (ca.crt)",
            "FAIL",
            f"CA certificate file not found: {ca_cert_path}",
            remediation=(
                f"Copy `certificates/ca.crt` from the central server (`goe`) to `{ca_cert_path}` "
                f"(e.g. `scp goe:/home/ubuntu/work/GOE/T6.1/Bloomspace-pca/certificates/ca.crt {ca_cert_path}`)."
            ),
        )
        return False, fleet_path_open_refused

    report.add(
        "Security / TLS",
        "Root CA certificate (ca.crt)",
        "PASS",
        f"Found {ca_cert_path}",
    )

    if not fleet_tcp_open:
        report.add(
            "Security / TLS",
            f"TLS / SAN & gRPC (h2) handshake ({superlink_host}:{fleet_port})",
            "WARN",
            "Skipped active TLS handshake because SuperLink Fleet TCP port is not currently open.",
            remediation="Start `run_superlink.sh` on the central server (`goe`) and re-run `check_network.sh` to verify TLS certificate SAN matching.",
        )
        return False, fleet_path_open_refused

    # Perform real TLS + ALPN h2 handshake
    try:
        ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(ca_cert_path))
        ctx.set_alpn_protocols(["h2"])
        with socket.create_connection((superlink_host, fleet_port), timeout=timeout) as raw_sock:
            with ctx.wrap_socket(raw_sock, server_hostname=superlink_host) as tls_sock:
                tls_ver = tls_sock.version()
                alpn = tls_sock.selected_alpn_protocol()
                cert = tls_sock.getpeercert()
                sans = [ f"{k}:{v}" for k, v in cert.get("subjectAltName", []) ] if cert else []
                report.add(
                    "Security / TLS",
                    f"TLS / SAN & gRPC (h2) handshake ({superlink_host}:{fleet_port})",
                    "PASS",
                    f"Verified {tls_ver} (ALPN={alpn!r}, SANs={', '.join(sans)})",
                )
                return True, False
    except ssl.SSLCertVerificationError as exc:
        report.add(
            "Security / TLS",
            f"TLS / SAN & gRPC (h2) handshake ({superlink_host}:{fleet_port})",
            "FAIL",
            f"Certificate verification failed for {superlink_host!r}: {exc}",
            remediation=(
                f"Regenerate certificates on the central server (`goe`) including `{superlink_host}` in SANs:\n"
                f"      `./scripts/generate_certificates.sh --server-ip {superlink_host} --server-domain goe`\n"
                f"      and copy the updated `certificates/ca.crt` to `{ca_cert_path}` on this machine."
            ),
        )
        return False, False
    except ssl.SSLError as exc:
        if "WRONG_VERSION_NUMBER" in str(exc):
            rem = (
                "The central SuperLink appears to be running with `--insecure` (plaintext) while this node expects TLS. "
                "Restart SuperLink on `goe` with TLS certificates, or pass `--insecure`."
            )
        else:
            rem = f"Check TLS configuration on SuperLink ({superlink_host}:{fleet_port})."
        report.add(
            "Security / TLS",
            f"TLS / SAN & gRPC (h2) handshake ({superlink_host}:{fleet_port})",
            "FAIL",
            f"TLS handshake error: {exc}",
            remediation=rem,
        )
        return False, False
    except Exception as exc:
        report.add(
            "Security / TLS",
            f"TLS / SAN & gRPC (h2) handshake ({superlink_host}:{fleet_port})",
            "FAIL",
            f"Handshake failed: {exc}",
            remediation=f"Verify that `flower-superlink` is running on `{superlink_host}:{fleet_port}`.",
        )
        return False, False


def print_report(
    report: ReadinessReport,
    superlink_addr: str,
    partition_id: int,
    data_dir: Path,
    data_file: Optional[str],
    output_dir: Path,
    ca_cert_path: Path,
    clientapp_port: int,
    insecure: bool,
) -> None:
    """Render a formatted human-readable readiness report and remediation summary."""
    icons = {"PASS": "[PASS]", "WARN": "[WARN]", "FAIL": "[FAIL]"}
    print("=" * 78)
    print("Bloomspace-PCA Client Site Pre-Flight & Network Readiness Check")
    print("=" * 78)
    print(f"  Node Hostname:     {report.hostname}")
    print(f"  Local IPs:         {', '.join(report.local_ips)}")
    print(f"  Partition ID:      {report.partition_id}")
    print(f"  Central SuperLink: {report.superlink_target}")
    print(f"  TLS Enabled:       {report.tls_enabled}")
    print("-" * 78)

    for item in report.checks:
        icon = icons.get(item.status, f"[{item.status}]")
        print(f"  {icon:6s} {item.category:15s} | {item.name}: {item.detail}")

    print("-" * 78)
    failures = [c for c in report.checks if c.status == "FAIL"]
    warnings = [c for c in report.checks if c.status == "WARN"]

    if report.overall_status == "READY":
        print("STATUS SUMMARY: READY FOR FEDERATED COMPUTATION")
        print("All local environment, dataset, network, and TLS checks passed.")
        cmd_parts = [
            "./scripts/run_supernode.sh",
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
        print("\nLaunch command for this node:")
        print(f"  {' '.join(cmd_parts)}")
    elif report.overall_status == "WAITING_FOR_SUPERLINK":
        print("STATUS SUMMARY: NETWORK PATH OPEN — WAITING FOR CENTRAL SUPERLINK STARTUP")
        print(
            "Local node is properly configured and the firewall path to the central server is open,\n"
            "but flower-superlink is not currently listening on the target port."
        )
    else:
        print(f"STATUS SUMMARY: NOT READY ({len(failures)} blocking issue(s), {len(warnings)} warning(s))")

    action_items = [c for c in report.checks if c.remediation and c.status in ("FAIL", "WARN")]
    if action_items:
        print("\nActionable Configuration & Remediation Steps:")
        for idx, item in enumerate(action_items, start=1):
            print(f"  {idx}. [{item.status}] {item.name}:")
            print(f"      {item.remediation}")
    print("=" * 78)


def main() -> int:
    """CLI entry point for pre-flight client readiness check."""
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Verify client node readiness, network reachability, and TLS handshake with Central SuperLink."
    )
    parser.add_argument(
        "--superlink",
        default=os.environ.get("SUPERLINK_ADDRESS", "192.168.1.210:9092"),
        help="Central SuperLink Fleet API address <HOST:PORT> (default: 192.168.1.210:9092).",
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
        default=Path(os.environ.get("DATA_DIR", str(repo_root / "data"))),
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
        default=Path(os.environ.get("OUTPUT_DIR", str(repo_root / "FedPCA" / "output_dir"))),
        help="Base output directory for client results.",
    )
    default_ca = repo_root / "certificates" / "ca.crt"
    if not default_ca.is_file() and (repo_root / "certificates" / "goe-ca.crt").is_file():
        default_ca = repo_root / "certificates" / "goe-ca.crt"
    parser.add_argument(
        "--root-certificates",
        type=Path,
        default=Path(os.environ.get("ROOT_CERTIFICATES", str(default_ca))),
        help="Path to Root CA certificate (default: certificates/ca.crt or certificates/goe-ca.crt).",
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
        help="Exit 0 if local node and network firewall path are ready (ECONNREFUSED) even if SuperLink is not running yet.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    args = parser.parse_args()
    superlink_host, fleet_port = parse_host_port(args.superlink, default_port=9092)
    clientapp_port = args.port if args.port is not None else (9094 + args.partition_id)

    report = ReadinessReport(
        hostname=socket.gethostname(),
        local_ips=get_local_ips(),
        partition_id=args.partition_id,
        superlink_target=f"{superlink_host}:{fleet_port}",
        tls_enabled=not args.insecure,
        overall_status="NOT_READY",
    )

    check_local_environment(report, repo_root, args.host, clientapp_port)
    check_data_and_output(report, args.partition_id, args.data_dir, args.data_file, args.output_dir)
    handshake_ok, path_open_refused = check_network_and_tls(
        report,
        superlink_host=superlink_host,
        fleet_port=fleet_port,
        control_port=args.control_port,
        ca_cert_path=args.root_certificates,
        insecure=args.insecure,
        timeout=args.timeout,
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
            superlink_addr=f"{superlink_host}:{fleet_port}",
            partition_id=args.partition_id,
            data_dir=args.data_dir,
            data_file=args.data_file,
            output_dir=args.output_dir,
            ca_cert_path=args.root_certificates,
            clientapp_port=clientapp_port,
            insecure=args.insecure,
        )

    if report.overall_status == "READY":
        return 0
    if report.overall_status == "WAITING_FOR_SUPERLINK" and args.allow_superlink_offline:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
