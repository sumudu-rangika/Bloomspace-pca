# Multi-Machine Deployment Guide

## 0. Setup (Every Machine)

```bash
uv sync --frozen --python 3.13
```

## 1. Firewall / Ports to Open

- **Central Server (`goe`)**:
  - Open inbound **TCP `9092`** (restrict to partner client IPs) — Flower Fleet API.
  - Open inbound **TCP `9093`** *only* if submitting runs from another machine (keep closed / localhost-only when running `run_federated.sh` directly on the central server).
  - Open inbound **TCP `22`** if remote clients connect via SSH tunnel.
- **Client Machines**:
  - **No inbound ports need to be opened.**
  - Allow outbound **TCP `9092`** to the central server (or outbound **TCP `22`** if using an SSH tunnel).
  - Localhost-only port `9094 + ID` is used internally by Flower and is never exposed externally.

```bash
# Example UFW rules on Central Server (replace <CLIENT_IP> for each partner site):
sudo ufw allow from <CLIENT_IP> to any port 9092 proto tcp
```

## 2. TLS Certificates

The public Root CA certificate for `goe` (`194.210.121.88` / `192.168.1.210`) is distributed in this repository at `certificates/goe-ca.crt`. Private keys (`ca.key`, `server.key`) stay on the central server only.

To regenerate certificates for a different central server (run on the central server only):

```bash
./scripts/generate_certificates.sh \
  --server-ip <SUPERLINK_LAN_IP> \
  --server-ip <SUPERLINK_PUBLIC_IP> \
  --server-domain <SUPERLINK_HOSTNAME>

# Copy only the public CA cert to client machines:
scp certificates/ca.crt <user>@<client-host>:<repo-path>/certificates/ca.crt
```

## 3. Start Central SuperLink (Central Server)

```bash
./scripts/run_superlink.sh \
  --fleet-host 0.0.0.0 --fleet-port 9092 \
  --control-host 127.0.0.1 --control-port 9093
```

## 4. Pre-Flight Network & TLS Check (Each Client Machine)

```bash
./scripts/check_network.sh \
  --superlink <SUPERLINK_IP>:9092 \
  --partition-id <ID> \
  --data-dir ./data \
  --data-file <SITE_GENOTYPES.tsv.gz> \
  --output-dir ./FedPCA/output_dir \
  --root-certificates ./certificates/goe-ca.crt
```

If port `9092` is blocked by a perimeter firewall, open an SSH tunnel first and target `127.0.0.1:19092`:

```bash
ssh -f -N -L 19092:127.0.0.1:9092 <user>@<CENTRAL_HOST>

./scripts/check_network.sh \
  --superlink 127.0.0.1:19092 \
  --partition-id <ID> \
  --data-dir ./data \
  --data-file <SITE_GENOTYPES.tsv.gz> \
  --root-certificates ./certificates/goe-ca.crt
```

## 5. Start SuperNode (Each Client Machine)

Assign a unique `--partition-id` (`0`, `1`, `2`, ...) to each site:

```bash
./scripts/run_supernode.sh \
  --superlink <SUPERLINK_IP>:9092 \
  --partition-id <ID> \
  --data-dir ./data \
  --data-file <SITE_GENOTYPES.tsv.gz> \
  --output-dir ./FedPCA/output_dir \
  --root-certificates ./certificates/goe-ca.crt
```

*(For tunneled sites, replace `<SUPERLINK_IP>:9092` with `127.0.0.1:19092`.)*

## 6. Run Federated PCA (Central Server)

```bash
FEDPCA_CLIENT_WAIT_TIMEOUT=60 ./scripts/run_federated.sh \
  --superlink 127.0.0.1:9093 \
  --root-certificates ./certificates/goe-ca.crt \
  --expected-clients <N_CLIENTS> \
  --num-components 10 \
  --n-iter 5 \
  --secagg-mode basic \
  --log-transform false \
  --random-seed 42
```

## 7. Verify Cross-Site Consensus

After collecting client output directories (`client_0`, `client_1`, ...):

```bash
.venv/bin/python scripts/verify_distributed_outputs.py \
  ./FedPCA/output_dir/client_0 \
  ./FedPCA/output_dir/client_1
```

## Notes

- Recommended uplink for genome-wide panels (~200k SNPs, `k=10`, ~17 MB/round): `>= 5 Mbps`.
- Local insecure testing: pass `--insecure` to `run_superlink.sh`, `run_supernode.sh`, `check_network.sh`, and `run_federated.sh`.
