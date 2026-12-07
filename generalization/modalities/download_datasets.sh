#!/usr/bin/env bash
# Download the modality-adaptation benchmark data without overwriting existing files.
# Usage: bash download_datasets.sh [all|graph|timeseries|tabular|video]
set -euo pipefail

DATA_DIR="${LLMPECKER_MODALITY_DATA:-data/raw/generalization/modalities}"
TARGET="${1:-all}"
mkdir -p "${DATA_DIR}"

download() {
  local url="$1"
  local destination="$2"
  if [[ -s "${destination}" ]]; then
    echo "[skip] Already present: ${destination}"
    return
  fi
  echo "[download] ${url}"
  curl --fail --location --retry 3 --retry-delay 3 --continue-at - --output "${destination}" "${url}"
}

is_rar_archive() {
  local archive="$1"
  [[ -s "${archive}" ]] && head -c 7 "${archive}" | grep -q $'Rar!\x1a\x07'
}

download_rar() {
  local url="$1"
  local destination="$2"
  if is_rar_archive "${destination}"; then
    echo "[skip] Verified RAR archive: ${destination}"
    return
  fi
  if [[ -e "${destination}" ]]; then
    local invalid_path="${destination}.invalid-$(date +%Y%m%d-%H%M%S)"
    mv -- "${destination}" "${invalid_path}"
    echo "[video] Invalid download preserved as ${invalid_path}"
  fi
  echo "[download] ${url}"
  curl --fail --location --retry 3 --retry-delay 3 --continue-at - --output "${destination}" "${url}"
  if ! is_rar_archive "${destination}"; then
    local invalid_path="${destination}.invalid-$(date +%Y%m%d-%H%M%S)"
    mv -- "${destination}" "${invalid_path}"
    echo "[video] Download did not produce a RAR archive; preserved as ${invalid_path}" >&2
    exit 1
  fi
}

download_graph() {
  local graph_root="${DATA_DIR}/tgb"
  local archive="${graph_root}/tgbl-review-v2.zip"
  if [[ -d "${graph_root}/tgbl_review" || -d "${graph_root}/tgbl-review" || \
        ( -f "${graph_root}/tgbl-review_edgelist_v2.csv" && \
          -f "${graph_root}/tgbl-review_val_ns_v2.pkl" && \
          -f "${graph_root}/tgbl-review_test_ns_v2.pkl" ) ]]; then
    echo "[skip] tgbl-review is already present under ${graph_root}"
    return
  fi
  # This is the official v2 URL in TGB's current metadata. Direct download
  # avoids py-tgb's Python >=3.9 / NumPy >=2 dependency requirements.
  mkdir -p "${graph_root}"
  # curl may leave a valid-looking but incomplete ZIP when a large transfer is
  # interrupted. Keep it: the direct curl command below resumes it with -C -.
  if [[ -s "${archive}" ]] && unzip -tqq "${archive}" >/dev/null 2>&1; then
    echo "[skip] Verified graph archive: ${archive}"
  else
    if [[ -s "${archive}" ]]; then
      echo "[graph] Incomplete archive detected; resuming from the existing partial download."
    fi
    echo "[download] tgbl-review-v2"
    curl --fail --location --retry 3 --retry-delay 3 --continue-at - \
      --output "${archive}" \
      "https://object-arbutus.alliancecan.ca/swift/v1/14c95234f6cd4a21a47deafe20cce2a7/tgb/tgbl-review-v2.zip"
  fi
  if ! unzip -tqq "${archive}" >/dev/null 2>&1; then
    echo "[graph] Download is still incomplete; rerun the same command to retry." >&2
    exit 1
  fi
  unzip -q "${archive}" -d "${graph_root}"
  echo "[graph] Extracted tgbl-review v2 under ${graph_root}"
}

download_timeseries() {
  local archive="${DATA_DIR}/gas+sensor+array+drift+dataset.zip"
  local destination="${DATA_DIR}/gas_sensor_array_drift"
  download "https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip" "${archive}"
  if [[ -f "${destination}/batch1.dat" ]]; then
    echo "[skip] Gas Sensor batches are already extracted: ${destination}"
    return
  fi
  mkdir -p "${destination}"
  unzip -q -j "${archive}" 'Dataset/batch*.dat' -d "${destination}"
  echo "[timeseries] Extracted batch1.dat ... batch10.dat to ${destination}"
}

download_tabular() {
  # ELEC2: 45,312 chronologically ordered instances and six numeric features.
  download \
    "https://raw.githubusercontent.com/scikit-multiflow/streaming-datasets/master/elec.csv" \
    "${DATA_DIR}/elec2.csv"
}

download_video() {
  local video_root="${DATA_DIR}/hmdb51"
  mkdir -p "${video_root}"
  # Brown's legacy WordPress URLs currently return an HTML page. These are the
  # same files from the Serre Lab-maintained Hugging Face dataset repository.
  download_rar \
    "https://huggingface.co/datasets/Serrelab/hmdb51/resolve/main/hmdb51_org.rar?download=true" \
    "${video_root}/hmdb51_org.rar"
  download_rar \
    "https://huggingface.co/datasets/Serrelab/hmdb51/resolve/main/test_train_splits.rar?download=true" \
    "${video_root}/test_train_splits.rar"
  cat <<'EOF'
[video] Archives downloaded. The video archive contains one RAR per class. Extract with:
  unrar x data/raw/generalization/modalities/hmdb51/hmdb51_org.rar data/raw/generalization/modalities/hmdb51/class_archives/
  for archive in data/raw/generalization/modalities/hmdb51/class_archives/*.rar; do unrar x "$archive" data/raw/generalization/modalities/hmdb51/videos/; done
  unrar x data/raw/generalization/modalities/hmdb51/test_train_splits.rar data/raw/generalization/modalities/hmdb51/splits/
EOF
}

case "${TARGET}" in
  all)
    download_graph
    download_timeseries
    download_tabular
    download_video
    ;;
  graph) download_graph ;;
  timeseries) download_timeseries ;;
  tabular) download_tabular ;;
  video) download_video ;;
  *)
    echo "Usage: bash $0 [all|graph|timeseries|tabular|video]" >&2
    exit 2
    ;;
esac
