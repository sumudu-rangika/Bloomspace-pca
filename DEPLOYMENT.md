# Multi-Machine Deployment Guide

All central server addresses, ports, and TLS settings live in flat TOML config files under `config/` (no IPs are hardcoded in scripts):

- [`config/local.toml`](config/local.toml) — localhost test deployment (`127.0.0.1:9092`, `use_tls = false` by default).
- [`config/goe_pilot.toml`](config/goe_pilot.toml) — pilot distributed deployment (central server public endpoint, `use_tls = true`, `certificates/goe-ca.crt`).

To target another central server, copy one of the files above and edit `superlink_address`, `use_tls`, and certificate paths. Setting `use_tls = false` displays an explicit unencrypted-traffic warning and should only be used for local testing.

---

## 1. Central Server (Coordinator / SuperLink)

### Requirements

- **System software** *(Python 3.13, Flower, NumPy, SciPy, scikit-learn are installed automatically by `uv`)*:
  - `git`, `bash`, [`uv`](https://docs.astral.sh/uv/)
  - `openssl` *(only needed when generating new TLS certificates)*
- **Ports to open:**
  - Inbound **TCP `9092`** (restrict to partner client IPs) — Flower Fleet API.
  - Inbound **TCP `9093`** *only* if submitting runs from another machine (keep localhost-only when running `run_federated.sh` on the central server).
  - Inbound **TCP `22`** *only* if remote clients connect via SSH tunnel.
- **Files:** TLS certificates (`certificates/ca.crt`, `certificates/server.crt`, `certificates/server.key`) when `use_tls = true`. Private keys stay on the central server only.
- **Memory & network:** `>= 2 GB` free RAM (`>= 4 GB` if also running a local client SuperNode); `>= 10 Mbps` symmetric bandwidth recommended for ~200k-SNP panels.
- **Clock:** System clock synchronized via NTP (`<= 5s` skew between server and clients is enforced by Flower node authentication).

```bash
# Example UFW rule on Central Server (repeat per partner client IP):
sudo ufw allow from <CLIENT_IP> to any port 9092 proto tcp
```

### 1.1 Setup

```bash
git clone https://github.com/sumudu-rangika/Bloomspace-pca.git
cd Bloomspace-pca
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen --python 3.13
```

### 1.2 TLS Certificates

For `goe_pilot`, the public Root CA certificate is already committed at `certificates/goe-ca.crt`. To generate certificates for a new central server:

```bash
./scripts/generate_certificates.sh \
  --server-ip <SUPERLINK_LAN_IP> \
  --server-ip <SUPERLINK_PUBLIC_IP> \
  --server-domain <SUPERLINK_HOSTNAME>

# Distribute ONLY the public CA certificate to each client machine:
scp certificates/ca.crt <user>@<client-host>:<repo-path>/certificates/ca.crt
```

### 1.3 Pre-Flight Check (`--dry-run`) & Start SuperLink

Verify Python/Flower `.venv`, bind ports (`9092`/`9093`), and matching TLS cert/key/CA files before launching:

```bash
./scripts/run_superlink.sh --config config/goe_pilot.toml --dry-run
```

Once `OVERALL STATUS: READY`, remove `--dry-run` to start SuperLink (keep running in a terminal, `tmux`, or `screen`):

```bash
./scripts/run_superlink.sh --config config/goe_pilot.toml --client-wait-timeout 300
```

*(For local testing: `./scripts/run_superlink.sh --config config/local.toml`.)*

### 1.4 Submit Federated PCA Run

Once all `<N_CLIENTS>` client SuperNodes are connected, verify readiness (`--dry-run`) or submit the run from a second terminal on the central server:

```bash
./scripts/run_federated.sh \
  --config config/goe_pilot.toml \
  --expected-clients <N_CLIENTS> \
  --num-components 10 \
  --n-iter 5 \
  --secagg-mode basic \
  --log-transform false \
  --random-seed 42
```

### 1.5 Stop Server Daemon

```bash
pkill -f "[f]lower-super"
```

---

## 2. Client Sites (SuperNode)

### Requirements

- **System software** *(Python 3.13, Flower, NumPy, SciPy, scikit-learn are installed automatically by `uv`)*:
  - `git`, `bash`, [`uv`](https://docs.astral.sh/uv/)
  - `ssh` *(only if connecting via SSH tunnel)*
- **Ports to open:**
  - **No inbound ports need to be opened.**
  - Outbound **TCP `9092`** to the central server (or outbound **TCP `22`** if using an SSH tunnel).
  - Localhost-only port `9094 + ID` free (used internally by Flower; never exposed externally).
- **Files & data:**
  - Public Root CA certificate (`certificates/goe-ca.crt` is included in the repository for `goe_pilot`).
  - Tab-delimited genotype matrix (`.tsv` or `.tsv.gz`): **rows = SNPs/features** (identical feature IDs and exact same row order across all sites) and **columns = samples** (`0`/`1`/`2` dosages).
  - Writable output directory.
- **Memory & network:** `>= 2 GB` free RAM and `>= 10 Mbps` symmetric bandwidth (up & down) recommended for genome-wide panels (~200k SNPs, `k=10`, ~17 MB/round, keeping transfers below Flower's 30s heartbeat timeout).
- **Clock:** System clock synchronized via NTP (`<= 5s` skew between server and clients is enforced by Flower node authentication).

### 2.1 Setup

```bash
git clone https://github.com/sumudu-rangika/Bloomspace-pca.git
cd Bloomspace-pca
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen --python 3.13
```

### 2.2 Pre-Flight Readiness Check (`--dry-run`)

Run `run_supernode.sh` with `--dry-run` using the exact config and dataset arguments you intend to launch with. It adapts checks automatically to your config (`use_tls`, local vs. remote server) and prints a `[x]` / `[!]` / `[ ]` checklist with numbered **HOW TO PROGRESS** steps (`exit 0` = ready, `exit 1` = action needed):

```bash
./scripts/run_supernode.sh \
  --config config/goe_pilot.toml \
  --partition-id <ID> \
  --data-dir ./data \
  --data-file <SITE_GENOTYPES.tsv.gz> \
  --output-dir ./FedPCA/output_dir \
  --dry-run
```

Optional dry-run flags:
- `--allow-superlink-offline` — exit `0` when local setup and firewall path are open (`ECONNREFUSED`) before SuperLink starts.
- `--json` — emit machine-readable JSON output.

If outbound port `9092` is blocked by a perimeter firewall, open an SSH tunnel first and override `--superlink 127.0.0.1:19092`:

```bash
ssh -f -N -L 19092:127.0.0.1:9092 <user>@<CENTRAL_HOST>

./scripts/run_supernode.sh \
  --config config/goe_pilot.toml \
  --superlink 127.0.0.1:19092 \
  --partition-id <ID> \
  --data-dir ./data \
  --data-file <SITE_GENOTYPES.tsv.gz> \
  --output-dir ./FedPCA/output_dir \
  --dry-run
```

Checklist legend:
- `[x]` Passed — requirement met.
- `[!]` Warning — non-blocking (e.g., SuperLink not started yet or TLS disabled in local config).
- `[ ]` Failed — blocking issue; follow the numbered **HOW TO PROGRESS** steps and re-run `--dry-run`.

### 2.3 Start Client SuperNode

Assign a unique integer `--partition-id` (`0`, `1`, `2`, ...) to each participating site, remove `--dry-run`, and keep running until the federated run finishes:

```bash
./scripts/run_supernode.sh \
  --config config/goe_pilot.toml \
  --partition-id <ID> \
  --data-dir ./data \
  --data-file <SITE_GENOTYPES.tsv.gz> \
  --output-dir ./FedPCA/output_dir
```

*(For SSH tunnel, pass `--superlink 127.0.0.1:19092`.)*

### 2.4 Outputs & Stop Client Daemon

Each site writes results to `<output-dir>/client_<ID>/` (`right_eigenvector.csv`, `left_eigenvector.csv`, `eigenvalue.csv`, `means_file.csv`, `stds_file.csv`). Stop the daemon after completion:

```bash
pkill -f "[f]lower-super"
```

---

## 3. Same-Machine ("Test") Mode & Cross-Site Verification

Run the 2-client simulated federation locally on a single machine:

```bash
./test.sh
```

Verify exact cross-site consensus across client output directories:

```bash
.venv/bin/python scripts/verify_distributed_outputs.py \
  <site_0_output>/client_0 \
  <site_1_output>/client_1
```
