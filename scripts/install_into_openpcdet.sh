#!/usr/bin/env bash
# install_into_openpcdet.sh
# Install PURM & Gated-FiLM custom VFE modules into an existing OpenPCDet checkout.
# Usage: bash scripts/install_into_openpcdet.sh /path/to/OpenPCDet

set -euo pipefail

OPENPCDET_DIR="${1:-./OpenPCDet}"
VFE_DST="${OPENPCDET_DIR}/pcdet/models/backbones_3d/vfe"

if [ ! -d "$VFE_DST" ]; then
  echo "Error: OpenPCDet VFE directory not found at: ${VFE_DST}"
  echo "Clone OpenPCDet first: git clone https://github.com/open-mmlab/OpenPCDet.git"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cp -v "${SCRIPT_DIR}"/pcdet_models/vfe/*.py "${VFE_DST}/"
echo ""
echo "Installed all PURM & Gated-FiLM VFE modules into ${VFE_DST}."
