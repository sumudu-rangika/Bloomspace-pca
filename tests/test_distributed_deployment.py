"""Unit and integration tests for multi-machine distributed deployment support."""

import json
import os
import socket
import ssl
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from flwr.app import Context, RecordDict

from FedPCA.client_app import (
    _state_paths,
    get_data_dir,
    get_data_file,
    get_output_dir,
    get_partition_id,
    init_pca,
    load_pca_state,
    save_pca_state,
)
from FedPCA.task import load_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent


def _get_free_port() -> int:
    """Return an available local TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_port(host: str, port: int, timeout: float = 20.0) -> None:
    """Block until a TCP port accepts connections or raise TimeoutError."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex((host, port)) == 0:
                return
        time.sleep(0.2)
    raise TimeoutError(f"Timed out waiting for {host}:{port} to accept connections")


def test_stateless_node_config_resolution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify stateless node_config, environment, and run_config resolution without global caching."""
    monkeypatch.delenv("FEDPCA_PARTITION_ID", raising=False)
    monkeypatch.delenv("FEDPCA_DATA_DIR", raising=False)
    monkeypatch.delenv("FEDPCA_DATA_FILE", raising=False)
    monkeypatch.delenv("FEDPCA_OUTPUT_DIR", raising=False)

    ctx0 = Context(
        run_id=101,
        node_id=1,
        node_config={
            "partition-id": 0,
            "data-dir": str(tmp_path / "site0_data"),
            "data-file": "cohort0.tsv.gz",
            "output-dir": str(tmp_path / "site0_out"),
        },
        state=RecordDict(),
        run_config={"data-dir": "./default_data", "output-dir": "./default_out"},
    )
    ctx1 = Context(
        run_id=101,
        node_id=2,
        node_config={
            "partition_id": 2,
            "data_dir": str(tmp_path / "site2_data"),
            "data_file": "cohort2.tsv.gz",
            "output_dir": str(tmp_path / "site2_out"),
        },
        state=RecordDict(),
        run_config={"data-dir": "./default_data", "output-dir": "./default_out"},
    )

    assert get_partition_id(ctx0) == 0
    assert get_partition_id(ctx1) == 2
    assert get_data_dir(ctx0) == str(tmp_path / "site0_data")
    assert get_data_dir(ctx1) == str(tmp_path / "site2_data")
    assert get_data_file(ctx0) == "cohort0.tsv.gz"
    assert get_data_file(ctx1) == "cohort2.tsv.gz"
    assert get_output_dir(ctx0) == str(tmp_path / "site0_out")
    assert get_output_dir(ctx1) == str(tmp_path / "site2_out")

    pca_file_0, scaled_file_0 = _state_paths(ctx0)
    pca_file_1, scaled_file_1 = _state_paths(ctx1)
    assert pca_file_0.parent == tmp_path / "site0_out" / ".client_state" / "run_101" / "client_0"
    assert pca_file_1.parent == tmp_path / "site2_out" / ".client_state" / "run_101" / "client_2"
    assert scaled_file_0 != scaled_file_1

    # Verify environment variable fallback when node_config is empty
    monkeypatch.setenv("FEDPCA_PARTITION_ID", "3")
    monkeypatch.setenv("FEDPCA_DATA_DIR", "/env/data")
    monkeypatch.setenv("FEDPCA_DATA_FILE", "env_file.tsv")
    monkeypatch.setenv("FEDPCA_OUTPUT_DIR", "/env/out")
    ctx_env = Context(
        run_id=101,
        node_id=3,
        node_config={},
        state=RecordDict(),
        run_config={"data-dir": "./default_data", "output-dir": "./default_out"},
    )
    assert get_partition_id(ctx_env) == 3
    assert get_data_dir(ctx_env) == "/env/data"
    assert get_data_file(ctx_env) == "env_file.tsv"
    assert get_output_dir(ctx_env) == "/env/out"


def test_load_dataset_with_explicit_file_and_directory(tmp_path: Path) -> None:
    """Verify load_dataset handles explicit data_file names, direct file paths, and missing files."""
    rng = np.random.default_rng(7)
    features = [f"SNP_{i}" for i in range(25)]
    samples = [f"SAMPLE_{j}" for j in range(6)]
    mat = rng.integers(0, 3, size=(25, 6)).astype(float)
    custom_file = tmp_path / "custom_site_genotypes.tsv.gz"
    pd.DataFrame(mat, index=features, columns=samples).to_csv(
        custom_file, sep="\t", compression="gzip"
    )

    df_rel, tab_rel = load_dataset(99, data_dir=tmp_path, data_file="custom_site_genotypes.tsv.gz")
    assert df_rel.shape == (25, 6)
    assert tab_rel.data.shape == (25, 6)

    df_direct, tab_direct = load_dataset(99, data_dir=custom_file)
    assert np.allclose(df_direct.values, df_rel.values)
    assert np.allclose(tab_direct.data, tab_rel.data)

    with pytest.raises(FileNotFoundError):
        load_dataset(0, data_dir=tmp_path, data_file="nonexistent.tsv.gz")


def test_atomic_state_persistence_and_seed_restoration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify save_pca_state and load_pca_state persist scaled.npy atomically and restore SVDS_RANDOM_STATE."""
    rng = np.random.default_rng(11)
    features = [f"SNP_{i}" for i in range(30)]
    samples = [f"S_{j}" for j in range(8)]
    mat = rng.integers(0, 3, size=(30, 8)).astype(float)
    data_file = tmp_path / "site.tsv.gz"
    pd.DataFrame(mat, index=features, columns=samples).to_csv(
        data_file, sep="\t", compression="gzip"
    )

    out_dir = tmp_path / "out"
    ctx = Context(
        run_id=555,
        node_id=10,
        node_config={
            "partition-id": 1,
            "data-dir": str(tmp_path),
            "data-file": "site.tsv.gz",
            "output-dir": str(out_dir),
        },
        state=RecordDict(),
        run_config={},
    )

    monkeypatch.setenv("SVDS_RANDOM_STATE", "12345")
    pca = init_pca(
        partition_id=1,
        k=2,
        n_iter=3,
        data_dir=str(tmp_path),
        output_dir=str(out_dir),
        log_transform=False,
        data_file="site.tsv.gz",
    )
    pca.read_input_files(pca.tabdata)
    pca.df = None
    pca.tabdata.data = None
    save_pca_state(ctx, pca, persist_scaled=True)

    # Simulate a fresh worker process where SVDS_RANDOM_STATE is not set in os.environ
    monkeypatch.delenv("SVDS_RANDOM_STATE", raising=False)
    restored = load_pca_state(ctx)
    assert os.environ.get("SVDS_RANDOM_STATE") == "12345"
    assert np.allclose(restored.tabdata.scaled, mat)


def test_end_to_end_tls_superlink_supernode_deployment(tmp_path: Path) -> None:
    """Spawn a real TLS-secured flower-superlink and 2 flower-supernode processes and verify federated PCA."""
    cert_dir = tmp_path / "certs"
    site_a_dir = tmp_path / "site_a"
    site_b_dir = tmp_path / "site_b"
    out_a_dir = tmp_path / "out_a"
    out_b_dir = tmp_path / "out_b"
    flwr_home = tmp_path / "flwr_home"
    for d in (site_a_dir, site_b_dir, out_a_dir, out_b_dir, flwr_home):
        d.mkdir(parents=True, exist_ok=True)

    # Create synthetic genotype datasets at two separate site paths with distinct filenames
    rng = np.random.default_rng(42)
    n_features = 80
    features = [f"SNP_{i}" for i in range(n_features)]
    for site_idx, (s_dir, fname) in enumerate(
        [(site_a_dir, "hospital_a.tsv.gz"), (site_b_dir, "hospital_b.tsv.gz")]
    ):
        mat = rng.integers(0, 3, size=(n_features, 12)).astype(float)
        # Ensure non-zero variance for every feature
        mat[:, 0] = 0.0
        mat[:, 1] = 2.0
        samples = [f"SITE{site_idx}_SAMPLE_{j}" for j in range(12)]
        pd.DataFrame(mat, index=features, columns=samples).to_csv(
            s_dir / fname, sep="\t", compression="gzip"
        )

    # 1. Generate TLS certificates
    subprocess.run(
        [
            str(REPO_ROOT / "scripts" / "generate_certificates.sh"),
            "--out-dir",
            str(cert_dir),
            "--server-ip",
            "127.0.0.1",
            "--server-domain",
            "localhost",
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    assert (cert_dir / "ca.crt").is_file()
    assert (cert_dir / "server.crt").is_file()
    assert (cert_dir / "server.key").is_file()

    fleet_port = _get_free_port()
    control_port = _get_free_port()
    node0_port = _get_free_port()
    node1_port = _get_free_port()

    processes: list[subprocess.Popen] = []
    try:
        # 2. Start SuperLink with TLS
        superlink_proc = subprocess.Popen(
            [
                str(REPO_ROOT / "scripts" / "run_superlink.sh"),
                "--fleet-host",
                "127.0.0.1",
                "--fleet-port",
                str(fleet_port),
                "--control-host",
                "127.0.0.1",
                "--control-port",
                str(control_port),
                "--ssl-certfile",
                str(cert_dir / "server.crt"),
                "--ssl-keyfile",
                str(cert_dir / "server.key"),
                "--ssl-ca-certfile",
                str(cert_dir / "ca.crt"),
            ],
            cwd=REPO_ROOT,
        )
        processes.append(superlink_proc)
        _wait_for_port("127.0.0.1", fleet_port, timeout=20.0)
        _wait_for_port("127.0.0.1", control_port, timeout=20.0)

        # 3. Start two isolated SuperNode processes (simulating two separate machines)
        node0_proc = subprocess.Popen(
            [
                str(REPO_ROOT / "scripts" / "run_supernode.sh"),
                "--superlink",
                f"127.0.0.1:{fleet_port}",
                "--partition-id",
                "0",
                "--data-dir",
                str(site_a_dir),
                "--data-file",
                "hospital_a.tsv.gz",
                "--output-dir",
                str(out_a_dir),
                "--port",
                str(node0_port),
                "--root-certificates",
                str(cert_dir / "ca.crt"),
            ],
            cwd=REPO_ROOT,
        )
        processes.append(node0_proc)

        node1_proc = subprocess.Popen(
            [
                str(REPO_ROOT / "scripts" / "run_supernode.sh"),
                "--superlink",
                f"127.0.0.1:{fleet_port}",
                "--partition-id",
                "1",
                "--data-dir",
                str(site_b_dir),
                "--data-file",
                "hospital_b.tsv.gz",
                "--output-dir",
                str(out_b_dir),
                "--port",
                str(node1_port),
                "--root-certificates",
                str(cert_dir / "ca.crt"),
            ],
            cwd=REPO_ROOT,
        )
        processes.append(node1_proc)

        # 4. Submit federated PCA run via run_federated.sh
        env = os.environ.copy()
        env["FLWR_HOME"] = str(flwr_home)
        env["FEDPCA_CLIENT_WAIT_TIMEOUT"] = "30"
        subprocess.run(
            [
                str(REPO_ROOT / "scripts" / "run_federated.sh"),
                "--superlink",
                f"127.0.0.1:{control_port}",
                "--root-certificates",
                str(cert_dir / "ca.crt"),
                "--expected-clients",
                "2",
                "--num-components",
                "2",
                "--n-iter",
                "2",
                "--secagg-mode",
                "basic",
                "--log-transform",
                "false",
                "--random-seed",
                "42",
            ],
            check=True,
            cwd=REPO_ROOT,
            env=env,
            timeout=240,
        )

        # 5. Verify outputs exist in each site's isolated output directory and reach consensus
        client0_out = out_a_dir / "client_0"
        client1_out = out_b_dir / "client_1"
        assert (client0_out / "right_eigenvector.csv").is_file()
        assert (client1_out / "right_eigenvector.csv").is_file()

        subprocess.run(
            [
                str(REPO_ROOT / ".venv" / "bin" / "python"),
                str(REPO_ROOT / "scripts" / "verify_distributed_outputs.py"),
                str(client0_out),
                str(client1_out),
            ],
            check=True,
            cwd=REPO_ROOT,
        )
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def test_check_network_script_diagnostics(tmp_path: Path) -> None:
    """Verify check_network.py detects READY, WAITING_FOR_SUPERLINK, and NOT_READY states with remediation."""
    cert_dir = tmp_path / "certs"
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    data_dir.mkdir(parents=True, exist_ok=True)

    features = [f"SNP_{i}" for i in range(10)]
    samples = [f"S_{j}" for j in range(4)]
    pd.DataFrame(np.ones((10, 4)), index=features, columns=samples).to_csv(
        data_dir / "site.tsv.gz", sep="\t", compression="gzip"
    )

    subprocess.run(
        [
            str(REPO_ROOT / "scripts" / "generate_certificates.sh"),
            "--out-dir",
            str(cert_dir),
            "--server-ip",
            "127.0.0.1",
            "--server-domain",
            "localhost",
        ],
        check=True,
        cwd=REPO_ROOT,
    )

    closed_port = _get_free_port()
    node_port = _get_free_port()

    # 1. Closed port (ECONNREFUSED) -> WAITING_FOR_SUPERLINK (exits 0 with --allow-superlink-offline)
    res_waiting = subprocess.run(
        [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            str(REPO_ROOT / "scripts" / "check_network.py"),
            "--superlink",
            f"127.0.0.1:{closed_port}",
            "--partition-id",
            "0",
            "--data-dir",
            str(data_dir),
            "--data-file",
            "site.tsv.gz",
            "--output-dir",
            str(out_dir),
            "--root-certificates",
            str(cert_dir / "ca.crt"),
            "--port",
            str(node_port),
            "--allow-superlink-offline",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert res_waiting.returncode == 0
    payload_waiting = json.loads(res_waiting.stdout)
    assert payload_waiting["overall_status"] == "WAITING_FOR_SUPERLINK"

    # 2. Missing dataset -> NOT_READY (exits 1) and plain-text checklist formatting
    res_missing_text = subprocess.run(
        [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            str(REPO_ROOT / "scripts" / "check_network.py"),
            "--profile",
            "local",
            "--superlink",
            f"127.0.0.1:{closed_port}",
            "--partition-id",
            "0",
            "--data-dir",
            str(data_dir),
            "--data-file",
            "missing.tsv.gz",
            "--output-dir",
            str(out_dir),
            "--root-certificates",
            str(cert_dir / "ca.crt"),
            "--port",
            str(node_port),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert res_missing_text.returncode == 1
    assert "WHAT THIS SITE HAS:" in res_missing_text.stdout
    assert "READINESS CHECKLIST" in res_missing_text.stdout
    assert "[x]" in res_missing_text.stdout
    assert "[ ] Genotype dataset file" in res_missing_text.stdout
    assert "Required:" in res_missing_text.stdout
    assert "Found:" in res_missing_text.stdout
    assert "HOW TO PROGRESS:" in res_missing_text.stdout

    res_missing = subprocess.run(
        [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            str(REPO_ROOT / "scripts" / "check_network.py"),
            "--profile",
            "local",
            "--superlink",
            f"127.0.0.1:{closed_port}",
            "--partition-id",
            "0",
            "--data-dir",
            str(data_dir),
            "--data-file",
            "missing.tsv.gz",
            "--output-dir",
            str(out_dir),
            "--root-certificates",
            str(cert_dir / "ca.crt"),
            "--port",
            str(node_port),
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert res_missing.returncode == 1
    payload_missing = json.loads(res_missing.stdout)
    assert payload_missing["overall_status"] == "NOT_READY"
    assert payload_missing["profile"] == "local"

    # 3. Live TLS listener -> READY (exits 0)
    tls_port = _get_free_port()
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(certfile=str(cert_dir / "server.crt"), keyfile=str(cert_dir / "server.key"))
    server_ctx.set_alpn_protocols(["h2"])

    raw_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    raw_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    raw_srv.bind(("127.0.0.1", tls_port))
    raw_srv.listen(5)

    stop_event = threading.Event()

    def _serve_tls() -> None:
        raw_srv.settimeout(0.5)
        while not stop_event.is_set():
            try:
                conn, _ = raw_srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                with server_ctx.wrap_socket(conn, server_side=True):
                    time.sleep(0.05)
            except Exception:
                conn.close()

    srv_thread = threading.Thread(target=_serve_tls, daemon=True)
    srv_thread.start()
    try:
        res_ready = subprocess.run(
            [
                str(REPO_ROOT / ".venv" / "bin" / "python"),
                str(REPO_ROOT / "scripts" / "check_network.py"),
                "--superlink",
                f"127.0.0.1:{tls_port}",
                "--partition-id",
                "0",
                "--data-dir",
                str(data_dir),
                "--data-file",
                "site.tsv.gz",
                "--output-dir",
                str(out_dir),
                "--root-certificates",
                str(cert_dir / "ca.crt"),
                "--port",
                str(node_port),
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        assert res_ready.returncode == 0
        payload_ready = json.loads(res_ready.stdout)
        assert payload_ready["overall_status"] == "READY"
    finally:
        stop_event.set()
        raw_srv.close()
        srv_thread.join(timeout=2)


def test_run_supernode_resolves_relative_paths_to_absolute(tmp_path: Path) -> None:
    """Verify scripts/run_supernode.sh canonicalizes relative data/output/cert paths before invoking flower-supernode."""
    rel_data = tmp_path / "rel_data"
    rel_out = tmp_path / "rel_out"
    rel_data.mkdir()
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    capture_file = tmp_path / "captured_args.txt"

    # Stub flower-supernode that records CLI arguments instead of starting a daemon
    stub = fake_bin / "flower-supernode"
    stub.write_text(
        f"#!/bin/bash\nprintf '%s\\n' \"$@\" > {capture_file}\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)

    # Create a temporary copy of run_supernode.sh pointing its PATH at fake_bin ahead of .venv/bin
    wrapper = tmp_path / "invoke_supernode.sh"
    script_text = (REPO_ROOT / "scripts" / "run_supernode.sh").read_text(encoding="utf-8")
    script_text = script_text.replace(
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"',
        f'SCRIPT_DIR="{REPO_ROOT}"',
    ).replace(
        'export PATH="$SCRIPT_DIR/.venv/bin:$PATH"',
        f'export PATH="{fake_bin}:$SCRIPT_DIR/.venv/bin:$PATH"',
    )
    wrapper.write_text(script_text, encoding="utf-8")
    wrapper.chmod(0o755)

    subprocess.run(
        [
            str(wrapper),
            "--profile",
            "local",
            "--partition-id",
            "1",
            "--data-dir",
            "./rel_data",
            "--data-file",
            "cohort.tsv.gz",
            "--output-dir",
            "./rel_out",
            "--insecure",
        ],
        check=True,
        cwd=tmp_path,
    )

    captured = capture_file.read_text(encoding="utf-8")
    assert f'data-dir="{rel_data.resolve()}"' in captured
    assert f'output-dir="{rel_out.resolve()}"' in captured
    assert 'data-file="cohort.tsv.gz"' in captured


def test_deployment_config_profiles_load_without_hardcoded_ips() -> None:
    """Verify config/deployments.toml defines both local and goe_pilot profiles and loads cleanly."""
    res_local = subprocess.run(
        [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            str(REPO_ROOT / "scripts" / "deployment_config.py"),
            "--profile",
            "local",
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    )
    assert "DEPLOY_PROFILE: local" in res_local.stdout
    assert "DEPLOY_FLEET_ADDRESS: 127.0.0.1:9092" in res_local.stdout

    res_goe = subprocess.run(
        [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            str(REPO_ROOT / "scripts" / "deployment_config.py"),
            "--profile",
            "goe_pilot",
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    )
    assert "DEPLOY_PROFILE: goe_pilot" in res_goe.stdout
    assert "DEPLOY_ROOT_CERTIFICATES:" in res_goe.stdout
    assert "goe-ca.crt" in res_goe.stdout

    res_goe_lan = subprocess.run(
        [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            str(REPO_ROOT / "scripts" / "deployment_config.py"),
            "--profile",
            "goe_pilot",
            "--use-lan",
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    )
    assert "DEPLOY_FLEET_ADDRESS: 192.168.1.210:9092" in res_goe_lan.stdout


def test_init_reduced_invariant_to_svd_sign_flips(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify init_reduced produces identical reduced_covariance despite cross-machine SVD sign flips."""
    from types import SimpleNamespace
    from FedPCA.FC_Federated_PCA import FCFederatedPCA

    rng = np.random.default_rng(123)
    n_features, n_samples, k, n_iter = 200, 15, 4, 3
    h_list = [np.linalg.qr(rng.standard_normal((n_features, k)))[0] for _ in range(n_iter)]
    scaled = rng.standard_normal((n_features, n_samples))

    def _make_site() -> FCFederatedPCA:
        site = FCFederatedPCA(k=k, n_iter=n_iter, log_transform=False)
        site.pca = SimpleNamespace(H_list=[h.copy() for h in h_list])
        site.tabdata = SimpleNamespace(scaled=scaled.copy())
        return site

    # Site A runs standard np.linalg.svd
    site_a = _make_site()
    cov_a = site_a.init_reduced()

    # Site B simulates another CPU/BLAS returning arbitrary opposite signs on half the columns
    orig_svd = np.linalg.svd
    flip_signs = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(k * n_iter)])

    def _flipped_svd(a, full_matrices=False, **kwargs):
        u, s, vt = orig_svd(a, full_matrices=full_matrices, **kwargs)
        return u * flip_signs[np.newaxis, : u.shape[1]], s, vt * flip_signs[: vt.shape[0], np.newaxis]

    monkeypatch.setattr(np.linalg, "svd", _flipped_svd)
    site_b = _make_site()
    cov_b = site_b.init_reduced()

    assert cov_a.shape == (k * n_iter - 1, k * n_iter - 1)
    assert np.allclose(site_a.pca.reduced, site_b.pca.reduced, atol=1e-12)
    assert np.allclose(cov_a, cov_b, atol=1e-12)
