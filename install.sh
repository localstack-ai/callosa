#!/usr/bin/env bash
set -euo pipefail

REPO="localstack-ai/callosa"
VERSION="v2.1.0"
WITH_TIER2=0
BINARY_ONLY=0

OS="$(uname -s)"
ARCH="$(uname -m)"

if [[ "$OS" == "Darwin" ]]; then
  DEFAULT_MODELS_DIR="${HOME}/Library/Application Support/callosa/models"
  DEFAULT_CONFIG_DIR="${HOME}/Library/Application Support/callosa"
else
  DEFAULT_MODELS_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/callosa/models"
  DEFAULT_CONFIG_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/callosa"
fi

INSTALL_DIR="${HOME}/.local/bin"
MODELS_DIR="${DEFAULT_MODELS_DIR}"
CONFIG_DIR="${DEFAULT_CONFIG_DIR}"

usage() {
  cat <<EOF
Callosa Installer (${VERSION})

Usage:
  install.sh [OPTIONS]

Options:
  --with-tier2, --all-models   Also download the optional Qwen3-0.6B Q8_0 sentence writer (610 MB)
  --binary-only                Install the Callosa binary only (skip Neural Thalamus model downloads)
  --version <tag>              Release tag to install (default: ${VERSION})
  --install-dir <dir>          Directory to place the 'callosa' binary (default: ${INSTALL_DIR})
  --models-dir <dir>           Directory to store Neural Thalamus models (default: ${MODELS_DIR})
  -h, --help                   Show this help text and exit

Examples:
  # Recommended: Callosa + fast 18 ms CPU memory filter (174 MB, 0 GPU VRAM)
  curl -fsSL https://raw.githubusercontent.com/${REPO}/main/install.sh | bash

  # Full cascade: add the optional 610 MB CPU sentence writer
  curl -fsSL https://raw.githubusercontent.com/${REPO}/main/install.sh | bash -s -- --with-tier2
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-tier2|--all-models)
      WITH_TIER2=1
      shift
      ;;
    --binary-only)
      BINARY_ONLY=1
      shift
      ;;
    --version)
      VERSION="${2:-}"
      [[ -n "$VERSION" ]] || { echo "Error: --version requires a tag (e.g. v2.1.0)" >&2; exit 1; }
      shift 2
      ;;
    --install-dir)
      INSTALL_DIR="${2:-}"
      [[ -n "$INSTALL_DIR" ]] || { echo "Error: --install-dir requires a path" >&2; exit 1; }
      shift 2
      ;;
    --models-dir)
      MODELS_DIR="${2:-}"
      [[ -n "$MODELS_DIR" ]] || { echo "Error: --models-dir requires a path" >&2; exit 1; }
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

RELEASE_BASE="https://github.com/${REPO}/releases/download/${VERSION}"

sha256_file() {
  local path="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$path" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$path" | awk '{print $1}'
  else
    echo ""
  fi
}

lookup_expected_sha() {
  local filename="$1"
  local sums_file="$2"
  awk -v f="$filename" '$2 == f || $2 == "*"f {print $1; exit}' "$sums_file"
}

download_file() {
  local url="$1"
  local dest="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fSL --progress-bar "$url" -o "$dest"
  elif command -v wget >/dev/null 2>&1; then
    wget -q --show-progress "$url" -O "$dest"
  else
    echo "Error: curl or wget is required to download files." >&2
    exit 1
  fi
}

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

SUMS_FILE="${TMP_DIR}/SHA256SUMS.txt"
echo "==> Fetching checksums for Callosa ${VERSION}..."
download_file "${RELEASE_BASE}/SHA256SUMS.txt" "$SUMS_FILE"

fetch_verified() {
  local asset="$1"
  local dest="$2"
  local expected
  expected="$(lookup_expected_sha "$asset" "$SUMS_FILE")"

  if [[ -f "$dest" && -n "$expected" ]]; then
    local existing_sha
    existing_sha="$(sha256_file "$dest")"
    if [[ "$existing_sha" == "$expected" ]]; then
      echo "==> Skipping ${asset} (already installed and SHA-256 verified)"
      return 0
    fi
  fi

  local tmp_out="${TMP_DIR}/${asset}"
  echo "==> Downloading ${asset}..."
  download_file "${RELEASE_BASE}/${asset}" "$tmp_out"

  if [[ -n "$expected" ]]; then
    local actual
    actual="$(sha256_file "$tmp_out")"
    if [[ -n "$actual" && "$actual" != "$expected" ]]; then
      echo "Error: SHA-256 mismatch for ${asset}!" >&2
      echo "  expected: ${expected}" >&2
      echo "  actual  : ${actual}" >&2
      exit 1
    fi
    echo "    SHA-256 verified (${actual:0:12}...)"
  fi

  mkdir -p "$(dirname "$dest")"
  mv -f "$tmp_out" "$dest"
}

# 1. Install binary
BIN_PATH="${INSTALL_DIR}/callosa"
if [[ "$OS" == "Linux" && "$ARCH" == "x86_64" ]]; then
  BIN_ASSET="callosa-${VERSION}-linux-x86_64"
  fetch_verified "$BIN_ASSET" "$BIN_PATH"
  chmod +x "$BIN_PATH"
else
  echo "==> Prebuilt binary not published for ${OS}/${ARCH}."
  if command -v cargo >/dev/null 2>&1; then
    echo "==> Building Callosa ${VERSION} from source with cargo..."
    cargo install --git "https://github.com/${REPO}.git" --tag "${VERSION}" --locked
    BIN_PATH="$(command -v callosa || echo "${CARGO_HOME:-${HOME}/.cargo}/bin/callosa")"
  else
    cat >&2 <<EOF
To install Callosa ${VERSION} on ${OS}/${ARCH}, install Rust and run:
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  cargo install --git https://github.com/${REPO}.git --tag ${VERSION} --locked
EOF
    exit 1
  fi
fi

# 2. Download Neural Thalamus CPU models
T1_DEST="${MODELS_DIR}/tier1_nano_int8.zip"
T2_DEST="${MODELS_DIR}/qwen3-0.6b-Q8_0.gguf"
INSTALLED_T1=0
INSTALLED_T2=0

if [[ "$BINARY_ONLY" -eq 0 ]]; then
  mkdir -p "$MODELS_DIR"
  fetch_verified "tier1_nano_int8.zip" "$T1_DEST"
  INSTALLED_T1=1

  if [[ "$WITH_TIER2" -eq 1 ]]; then
    fetch_verified "qwen3-0.6b-Q8_0.gguf" "$T2_DEST"
    INSTALLED_T2=1
  fi
fi

# 3. Write starter state.json on fresh installs only (never overwrite existing config)
STATE_FILE="${CONFIG_DIR}/state.json"
if [[ ! -f "$STATE_FILE" && "$INSTALLED_T1" -eq 1 ]]; then
  mkdir -p "$CONFIG_DIR"
  T2_JSON_PATH=""
  if [[ "$INSTALLED_T2" -eq 1 ]]; then
    T2_JSON_PATH="$T2_DEST"
  fi
  cat > "$STATE_FILE" <<EOF
{
  "cognitive": {
    "enabled": true,
    "enable_subconscious": true,
    "enable_conscious_verbs": true,
    "injection_style": "inner_voice",
    "inner_voice_format": "conversational",
    "inner_voice_prompt_mode": "universal_gated",
    "echo_inner_voice_downstream": false
  },
  "monitor": {
    "min_clause_tokens": 24,
    "max_window_tokens": 40,
    "max_entity_anchors": 4
  },
  "gate": {
    "cooldown_tokens": 150,
    "max_subconscious_interrupts": 6,
    "whisper_max_tokens": 320,
    "mem_max_tokens": 1200
  },
  "thalamus": {
    "mode": "cascade",
    "tier1_bundle_path": "${T1_DEST}",
    "tier1_tau_inject": 0.45,
    "tier2_gguf_path": "${T2_JSON_PATH}",
    "tier2_tau_inject": 0.35,
    "loop_min_clause": 5,
    "tier2_literal_fallback": true
  }
}
EOF
  echo "==> Wrote starter Neural Thalamus config to ${STATE_FILE}"
elif [[ -f "$STATE_FILE" ]]; then
  echo "==> Keeping existing config at ${STATE_FILE} (select 'Neural Thalamus' in Studio to enable auto-detected models)"
fi

echo
echo "Callosa ${VERSION} installed!"
echo "  Binary : ${BIN_PATH}"
if [[ "$INSTALLED_T1" -eq 1 ]]; then
  echo "  Tier 1 : ${T1_DEST} (18 ms CPU filter, 0 GPU VRAM)"
fi
if [[ "$INSTALLED_T2" -eq 1 ]]; then
  echo "  Tier 2 : ${T2_DEST} (optional CPU sentence writer)"
elif [[ "$BINARY_ONLY" -eq 0 ]]; then
  echo "  Tier 2 : (not installed — re-run with --with-tier2 anytime to add it)"
fi
echo
if [[ ":${PATH}:" == *":${INSTALL_DIR}:"* ]]; then
  echo "Start Callosa:"
  echo "  callosa"
else
  echo "Start Callosa (tip: add ${INSTALL_DIR} to your PATH):"
  echo "  ${BIN_PATH}"
fi
echo
echo "Dashboard : http://127.0.0.1:8790/studio"
echo "Agent URL : http://127.0.0.1:8790/v1"
