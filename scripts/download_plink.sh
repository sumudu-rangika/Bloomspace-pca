#!/usr/bin/env bash
# Download or extract PLINK 2.0 executable.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN_DIR="${ROOT_DIR}/bin"
PLINK_BIN="${BIN_DIR}/plink2"

mkdir -p "${BIN_DIR}"

# 1. Check if plink2 already exists in bin/
if [ -x "${PLINK_BIN}" ]; then
    echo "PLINK 2.0 binary found at ${PLINK_BIN}"
    "${PLINK_BIN}" --version
    exit 0
fi

# 2. Check if plink2 exists in system PATH
if command -v plink2 >/dev/null 2>&1; then
    SYSTEM_PLINK="$(command -v plink2)"
    echo "Found system PLINK 2.0 at ${SYSTEM_PLINK}"
    ln -sf "${SYSTEM_PLINK}" "${PLINK_BIN}"
    "${PLINK_BIN}" --version
    exit 0
fi

# 3. Check if downloaded zip exists in user's Downloads directory
DOWNLOAD_ZIP="/home/hugo/Downloads/plink2_linux_avx2_20240418.zip"
if [ -f "${DOWNLOAD_ZIP}" ]; then
    echo "Extracting local archive: ${DOWNLOAD_ZIP} -> ${BIN_DIR}"
    unzip -q -o "${DOWNLOAD_ZIP}" -d "${BIN_DIR}"
    chmod +x "${PLINK_BIN}"
    "${PLINK_BIN}" --version
    exit 0
fi

# 4. Fallback: Download latest PLINK 2.0 Linux AVX2 build
echo "Downloading PLINK 2.0 Linux AVX2 build..."
TMP_ZIP="$(mktemp --suffix=.zip)"
curl -fsSL "https://s3.amazonaws.com/plink2-assets/alpha5/plink2_linux_avx2_latest.zip" -o "${TMP_ZIP}"
unzip -q -o "${TMP_ZIP}" -d "${BIN_DIR}"
rm -f "${TMP_ZIP}"
chmod +x "${PLINK_BIN}"

echo "PLINK 2.0 installed successfully at ${PLINK_BIN}"
"${PLINK_BIN}" --version
