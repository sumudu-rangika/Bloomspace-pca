# Multi-Machine Deployment Guide

All central server addresses and TLS certificate paths live in [`config/deployments.toml`](config/deployments.toml) (no IPs are hardcoded in scripts):

- **`local`**: localhost test deployment (`127.0.0.1:9092` / `:9093`).
- **`goe_pilot`**: pilot deployment with central SuperLink on `goe` (uses `certificates/goe-ca.crt`; supports `--use-lan` for machines on the same cloud LAN).

Pass `--profile <local|goe_pilot>` to all scripts below.

---

## 1. Central Server (Coordinator / SuperLink)

### Requirements

- **System software** *(everything else—Python 3.13, Flower, NumPy, SciPy, scikit-learn—is installed by `uv`)*:
  - `git`, `bash`, [`uv`](https://docs.astral.sh/uv/)
  - `openssl` *(only needed if generating new TLS certificates)*
- **Ports to open:**
  - Inbound **TCP `9092`** (restrict to partner client IPs) — Flower Fleet API.
  - Inbound **TCP `9093`** *only* if submitting runs from another machine (keep localhost-only when running `run_federated.sh` on the central server).
  - Inbound **TCP `22`** *only* if remote clients connect via SSH tunnel.
- **Files:** TLS certificates (`certificates/ca.crt`, `certificates/server.crt`, `certificates/server.key`). Private keys stay on the central server only.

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

### 1.3 Start SuperLink

Keep running in a terminal, `tmux`, or `screen`:

```bash
./scripts/run_superlink.sh --profile goe_pilot --client-wait-timeout 300
```

*(For local testing: `./scripts/run_superlink.sh --profile local`.)*

### 1.4 Submit Federated PCA Run

Once all `<N_CLIENTS>` client SuperNodes are connected, trigger the computation from a second terminal on the central server:

```bash
./scripts/run_federated.sh \
  --profile goe_pilot \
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

- **System software** *(everything else—Python 3.13, Flower, NumPy, SciPy, scikit-learn—is installed by `uv`)*:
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
- **Network:** `>= 5 Mbps` uplink recommended for genome-wide panels (~200k SNPs, `k=10`, ~17 MB/round).

### 2.1 Setup

```bash
git clone https://github.com/sumudu-rangika/Bloomspace-pca.git
cd Bloomspace-pca
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen --python 3.13
```

### 2.2 Pre-Flight Connectivity & Readiness Check

Run [`scripts/check_network.sh`](scripts/check_network.sh) before joining a run. It prints what the site currently has, a `[x]` / `[!]` / `[ ]` checklist of requirements, and numbered **HOW TO PROGRESS** fix steps if anything fails (`exit 0` = ready, `exit 1` = action needed):

```bash
# Standard remote client (uses public address & CA from profile):
./scripts/check_network.sh \
  --profile goe_pilot \
  --partition-id <ID> \
  --data-dir ./data \
  --data-file <SITE_GENOTYPES.tsv.gz>

# Client on the same cloud LAN as goe (uses superlink_lan_address):
./scripts/check_network.sh \
  --profile goe_pilot \
  --use-lan \
  --partition-id <ID> \
  --data-dir ./data \
  --data-file <SITE_GENOTYPES.tsv.gz>

# Optional flags:
#   --allow-superlink-offline   exit 0 if firewall path is open (ECONNREFUSED) before SuperLink starts
#   --control-port 9093         also probe Control API port
#   --json                      emit machine-readable JSON
```

If outbound port `9092` is blocked by a perimeter firewall, open an SSH tunnel first and check against `127.0.0.1:19092`:

```bash
ssh -f -N -L 19092:127.0.0.1:9092 <user>@<CENTRAL_HOST>

./scripts/check_network.sh \
  --profile goe_pilot \
  --superlink 127.0.0.1:19092 \
  --partition-id <ID> \
  --data-dir ./data \
  --data-file <SITE_GENOTYPES.tsv.gz>
```

Checklist legend:
- `[x]` Passed — requirement met.
- `[!]` Warning — non-blocking (e.g., SuperLink not started yet or port already in use).
- `[ ]` Failed — blocking issue; follow the numbered **HOW TO PROGRESS** steps and re-run.

### 2.3 Start Client SuperNode

Assign a unique integer `--partition-id` (`0`, `1`, `2`, ...) to each participating site and keep running until the federated run finishes:

```bash
./scripts/run_supernode.sh \
  --profile goe_pilot \
  --partition-id <ID> \
  --data-dir ./data \
  --data-file <SITE_GENOTYPES.tsv.gz> \
  --output-dir ./FedPCA/output_dir
```

*(Add `--use-lan` on the same cloud LAN, or `--superlink 127.0.0.1:19092` when using an SSH tunnel.)*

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

*(For local plaintext debugging without TLS, pass `--insecure` to `run_superlink.sh`, `run_supernode.sh`, `check_network.sh`, and `run_federated.sh`.)*
