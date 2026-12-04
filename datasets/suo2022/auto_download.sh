#!/bin/bash
# Download Suo et al. 2022 (Science, DOI 10.1126/science.abo0510)
# "Mapping the developing human immune system across organs"
# Full PFI dataset from the Sanger cellgeni mirror (no sign-in needed).
# Hard-coded URL list only -- no autodiscovery.

set -euo pipefail

DATASET="Suo2022_PanFetalImmune"
BASE="https://cellgeni.cog.sanger.ac.uk/developmentcellatlas/fetal-immune"

# --- Files to download (add/remove here) ------------------------------------
FILES=(
    "${BASE}/PAN.A01.v01.raw_count.20210429.PFI.embedding.h5ad"                       # ~5.7 GB, full count matrix + scVI embedding
    "${BASE}/PAN.A01.v01.entire_data_normalised_log.20210429.full_obs.annotated.clean.csv" # ~235 MB, cell-level obs (anno_lvl_2_final_clean)
)
# ----------------------------------------------------------------------------

mkdir -p "${DATASET}"
cd "${DATASET}" || { echo "Failed to enter ${DATASET}"; exit 1; }

# Build the url list (one URL per line)
printf '%s\n' "${FILES[@]}" > urls_to_download.txt

echo "Downloading ${#FILES[@]} file(s) into $(pwd)"

if command -v aria2c >/dev/null 2>&1; then
    echo "Using aria2c (resumable, 5 parallel, 4 connections/host)..."
    aria2c -i urls_to_download.txt -j 5 -x 4 --continue=true --auto-file-renaming=false
elif command -v wget >/dev/null 2>&1; then
    echo "aria2c not found, falling back to wget (-c resume)..."
    wget -c -i urls_to_download.txt
else
    echo "Error: neither aria2c nor wget is installed." >&2
    rm -f urls_to_download.txt
    exit 1
fi

rm -f urls_to_download.txt

echo
echo "Download complete. Files in ${DATASET}/:"
ls -lh
