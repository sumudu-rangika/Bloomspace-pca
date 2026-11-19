#!/bin/bash
# Generate TLS certificates for Flower SuperLink and SuperNodes with SAN support
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/certificates}"
DAYS="${DAYS:-365}"
SERVER_IPS=()
SERVER_DOMAINS=("localhost")

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --server-ip)
      SERVER_IPS+=("$2")
      shift 2
      ;;
    --server-domain)
      SERVER_DOMAINS+=("$2")
      shift 2
      ;;
    --days)
      DAYS="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: $0 [--server-ip <IP>] [--server-domain <DOMAIN>] [--out-dir <DIR>] [--days <DAYS>]"
      exit 1
      ;;
  esac
done

# Always include IPv4 loopback in SANs and deduplicate entries
SERVER_IPS+=("127.0.0.1")
mapfile -t SERVER_IPS < <(printf '%s\n' "${SERVER_IPS[@]}" | awk '!seen[$0]++')
mapfile -t SERVER_DOMAINS < <(printf '%s\n' "${SERVER_DOMAINS[@]}" | awk '!seen[$0]++')

mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

echo "============================================="
echo "Generating TLS Certificates for Bloomspace-PCA"
echo "  Destination:  $OUT_DIR"
echo "  Validity:     $DAYS days"
echo "  Server IPs:   ${SERVER_IPS[*]}"
echo "  Domains:      ${SERVER_DOMAINS[*]}"
echo "============================================="

# 1. Generate Root CA with RFC 5280 strict X.509v3 CA extensions (required by Python 3.13+ / OpenSSL 3)
echo "--> Generating Certificate Authority (CA)..."
openssl req -x509 -newkey rsa:4096 -days "$DAYS" -nodes \
  -keyout ca.key -out ca.crt \
  -subj "/C=EU/O=Bloomspace-PCA/CN=Bloomspace-Root-CA" \
  -addext "basicConstraints=critical,CA:TRUE" \
  -addext "keyUsage=critical,keyCertSign,cRLSign" \
  -addext "subjectKeyIdentifier=hash" \
  2>/dev/null

# 2. Build SAN configuration file
SAN_CONFIG="san.cnf"
cat > "$SAN_CONFIG" <<EOF
[req]
distinguished_name = req_distinguished_name
req_extensions = v3_req
prompt = no

[req_distinguished_name]
C = EU
O = Bloomspace-PCA
CN = Bloomspace-Server

[v3_req]
basicConstraints = CA:FALSE
keyUsage = digitalSignature, keyEncipherment, dataEncipherment
extendedKeyUsage = serverAuth
subjectAltName = @alt_names

[alt_names]
EOF

ip_idx=1
for ip in "${SERVER_IPS[@]}"; do
  echo "IP.$ip_idx = $ip" >> "$SAN_CONFIG"
  ((ip_idx++))
done

dns_idx=1
for dom in "${SERVER_DOMAINS[@]}"; do
  echo "DNS.$dns_idx = $dom" >> "$SAN_CONFIG"
  ((dns_idx++))
done

# 3. Generate Server Key and CSR
echo "--> Generating Server certificate & private key with SANs..."
openssl req -newkey rsa:2048 -nodes \
  -keyout server.key -out server.csr \
  -config "$SAN_CONFIG" \
  2>/dev/null

# 4. Sign Server Certificate with Root CA
openssl x509 -req -in server.csr \
  -CA ca.crt -CAkey ca.key -CAcreateserial \
  -out server.crt -days "$DAYS" \
  -extfile "$SAN_CONFIG" -extensions v3_req \
  2>/dev/null

# 5. Generate Client Certificate for client nodes (if mTLS is needed)
echo "--> Generating Client certificate & private key..."
openssl req -newkey rsa:2048 -nodes \
  -keyout client.key -out client.csr \
  -subj "/C=EU/O=Bloomspace-PCA/CN=Bloomspace-Client" \
  2>/dev/null

openssl x509 -req -in client.csr \
  -CA ca.crt -CAkey ca.key -CAcreateserial \
  -out client.crt -days "$DAYS" \
  2>/dev/null

# Cleanup CSRs and temporary config
rm -f server.csr client.csr "$SAN_CONFIG" ca.srl
chmod 600 *.key
chmod 644 *.crt

echo "============================================="
echo "Certificates successfully created in $OUT_DIR:"
echo "  - ca.crt       (Root CA certificate; copy to all SuperNode & operator machines)"
echo "  - ca.key       (Root CA private key; keep secure on CA machine)"
echo "  - server.crt   (Server TLS certificate for flower-superlink)"
echo "  - server.key   (Server TLS private key for flower-superlink)"
echo "  - client.crt   (Client certificate)"
echo "  - client.key   (Client private key)"
echo "============================================="
