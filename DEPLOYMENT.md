# Multi-Machine Deployment Guide

## 0. Setup (Every Machine)

```bash
uv sync --frozen --python 3.13
```

## 1. Generate TLS Certificates (Central Server)

Include every IP/hostname clients will use to reach the SuperLink:

```bash
./scripts/generate_certificates.sh \
  --server-ip <SUPERLINK_LAN_IP> \
  --server-ip <SUPERLINK_PUBLIC_IP> \
  --server-domain <SUPERLINK_HOSTNAME>
```

Distribute **only** `certificates/ca.crt` to all client machines:

```bash
scp certificates/ca.crt <user>@<client-host>:<repo-path>/certificates/ca.crt
```

## 2. Start Central SuperLink (Central Server)

```bash
./scripts/run_superlink.sh \
  --fleet-host 0.0.0.0 --fleet-port 9092 \
  --control-host 127.0.0.1 --control-port 9093
```

## 3. Pre-Flight Network & TLS Check (Each Client Machine)

```bash
./scripts/check_network.sh \
  --superlink <SUPERLINK_IP>:9092 \
  --partition-id <ID> \
  --data-dir ./data \
  --data-file <SITE_GENOTYPES.tsv.gz> \
  --output-dir ./FedPCA/output_dir \
  --root-certificates ./certificates/ca.crt
```

If port `9092` is blocked by a perimeter firewall, open an SSH tunnel first and target `127.0.0.1:19092`:

```bash
ssh -f -N -L 19092:127.0.0.1:9092 <user>@<CENTRAL_HOST>

./scripts/check_network.sh \
  --superlink 127.0.0.1:19092 \
  --partition-id <ID> \
  --data-dir ./data \
  --data-file <SITE_GENOTYPES.tsv.gz> \
  --root-certificates ./certificates/ca.crt
```

## 4. Start SuperNode (Each Client Machine)

Assign a unique `--partition-id` (`0`, `1`, `2`, ...) to each site:

```bash
./scripts/run_supernode.sh \
  --superlink <SUPERLINK_IP>:9092 \
  --partition-id <ID> \
  --data-dir ./data \
  --data-file <SITE_GENOTYPES.tsv.gz> \
  --output-dir ./FedPCA/output_dir \
  --root-certificates ./certificates/ca.crt
```

*(For tunneled sites, replace `<SUPERLINK_IP>:9092` with `127.0.0.1:19092`.)*

## 5. Run Federated PCA (Central Server)

```bash
FEDPCA_CLIENT_WAIT_TIMEOUT=60 ./scripts/run_federated.sh \
  --superlink 127.0.0.1:9093 \
  --root-certificates ./certificates/ca.crt \
  --expected-clients <N_CLIENTS> \
  --num-components 10 \
  --n-iter 5 \
  --secagg-mode basic \
  --log-transform false \
  --random-seed 42
```

## 6. Verify Cross-Site Consensus

After collecting client output directories (`client_0`, `client_1`, ...):

```bash
.venv/bin/python scripts/verify_distributed_outputs.py \
  ./FedPCA/output_dir/client_0 \
  ./FedPCA/output_dir/client_1
```

## Ports & Network Requirements

| Port | Direction | Service |
| :---: | :--- | :--- |
| `9092/TCP` | Client -> Central Server | Flower Fleet API (gRPC over TLS 1.3) |
| `9093/TCP` | Operator -> Central Server | Flower Control API (HTTPS; localhost if run on central server) |
| `9094 + ID` | Localhost only | Per-node SuperNode Runtime HTTP API |

- Recommended uplink for genome-wide panels (~200k SNPs, `k=10`, ~17 MB/round): `>= 5 Mbps`.
- Local insecure testing: pass `--insecure` to `run_superlink.sh`, `run_supernode.sh`, `check_network.sh`, and `run_federated.sh`.
