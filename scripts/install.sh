#!/usr/bin/env sh
# Zero-dependency POSIX installer for prebuilt zerollama GitHub Releases.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/ewhal/zerollama/master/scripts/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/ewhal/zerollama/master/scripts/install.sh | sh -s -- --version v0.40.25
#   ./scripts/install.sh --dry-run --version v0.1.0
set -eu

REPO="${ZEROLLAMA_REPO:-ewhal/zerollama}"
VERSION="${ZEROLLAMA_VERSION:-latest}"
INSTALL_DIR="${ZEROLLAMA_INSTALL_DIR:-$HOME/.local/bin}"
DRY_RUN=0
TMP_DIR=""

usage() {
  cat <<'EOF'
Install prebuilt zerollama from GitHub Releases (verifies SHA-256 checksum).

Usage:
  install.sh [options]

Options:
  --version <vX.Y.Z|latest>  Release tag to install (default: latest)
  --repo <owner/repo>        GitHub repository (default: ewhal/zerollama)
  --dir <install_dir>        Destination directory (default: $ZEROLLAMA_INSTALL_DIR or $HOME/.local/bin)
  --dry-run                  Print resolved platform, URLs, and install path without downloading
  -h, --help                 Show this help message

Environment:
  ZEROLLAMA_INSTALL_DIR      Override default install directory
  ZEROLLAMA_REPO             Override default GitHub repository
  ZEROLLAMA_VERSION          Override default release version

Examples:
  curl -fsSL https://raw.githubusercontent.com/ewhal/zerollama/master/scripts/install.sh | sh
  ./scripts/install.sh --version v0.40.25 --dir /usr/local/bin
  ./scripts/install.sh --dry-run --version v0.1.0
EOF
}

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

info() {
  printf '>>> %s\n' "$*"
}

cleanup() {
  if [ -n "${TMP_DIR}" ] && [ -d "${TMP_DIR}" ]; then
    rm -rf "${TMP_DIR}"
  fi
}

parse_args() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --version)
        [ $# -ge 2 ] || die "--version requires a value"
        VERSION="$2"
        shift 2
        ;;
      --version=*)
        VERSION="${1#--version=}"
        shift
        ;;
      --repo)
        [ $# -ge 2 ] || die "--repo requires a value"
        REPO="$2"
        shift 2
        ;;
      --repo=*)
        REPO="${1#--repo=}"
        shift
        ;;
      --dir)
        [ $# -ge 2 ] || die "--dir requires a value"
        INSTALL_DIR="$2"
        shift 2
        ;;
      --dir=*)
        INSTALL_DIR="${1#--dir=}"
        shift
        ;;
      --dry-run)
        DRY_RUN=1
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "unknown argument: $1 (run with --help for usage)"
        ;;
    esac
  done

  [ -n "${VERSION}" ] || die "--version cannot be empty"
  [ -n "${REPO}" ] || die "--repo cannot be empty"
  [ -n "${INSTALL_DIR}" ] || die "--dir cannot be empty"
}

detect_platform() {
  raw_os="$(uname -s)"
  case "${raw_os}" in
    Darwin) OS="darwin" ;;
    Linux)  OS="linux" ;;
    *)
      die "unsupported OS: ${raw_os} (supported: Darwin, Linux)"
      ;;
  esac

  raw_arch="$(uname -m)"
  case "${raw_arch}" in
    arm64|aarch64) ARCH="arm64" ;;
    x86_64|amd64)  ARCH="amd64" ;;
    *)
      die "unsupported architecture: ${raw_arch} (supported: arm64/aarch64, x86_64/amd64)"
      ;;
  esac

  if [ "${OS}" = "darwin" ] && [ "${ARCH}" = "amd64" ]; then
    die "unsupported prebuilt target: darwin-amd64 (prebuilt releases cover darwin-arm64, linux-amd64, linux-arm64; see docs/development.md to build from source)"
  fi

  TARGET="${OS}-${ARCH}"
}

download_file() {
  url="$1"
  dest="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL -o "${dest}" "${url}" || die "failed to download ${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "${dest}" "${url}" || die "failed to download ${url}"
  else
    die "neither curl nor wget is available on PATH"
  fi
}

sha256_file() {
  file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${file}" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "${file}" | awk '{print tolower($1)}'
  else
    die "SHA-256 verification tool missing (need sha256sum or shasum); refusing unverified install"
  fi
}

lookup_checksum() {
  sums_file="$1"
  archive_name="$2"
  awk -v target="${archive_name}" '
    NF >= 2 {
      f = $2
      sub(/^\*/, "", f)
      sub(/^\.\//, "", f)
      if (f == target) {
        print tolower($1)
        found = 1
        exit 0
      }
    }
    END { if (!found) exit 1 }
  ' "${sums_file}"
}

main() {
  parse_args "$@"
  detect_platform

  ARCHIVE="zerollama-${TARGET}.tar.gz"
  if [ "${VERSION}" = "latest" ]; then
    BASE_URL="https://github.com/${REPO}/releases/latest/download"
  else
    BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
  fi
  ARCHIVE_URL="${BASE_URL}/${ARCHIVE}"
  CHECKSUMS_URL="${BASE_URL}/SHA256SUMS"
  DEST_BIN="${INSTALL_DIR}/zerollama"

  if [ "${DRY_RUN}" -eq 1 ]; then
    info "dry-run: resolved installation plan"
    printf '  repo:        %s\n' "${REPO}"
    printf '  version:     %s\n' "${VERSION}"
    printf '  platform:    %s (%s/%s)\n' "${TARGET}" "${OS}" "${ARCH}"
    printf '  archive:     %s\n' "${ARCHIVE_URL}"
    printf '  checksums:   %s\n' "${CHECKSUMS_URL}"
    printf '  install_bin: %s\n' "${DEST_BIN}"
    exit 0
  fi

  command -v tar >/dev/null 2>&1 || die "tar is required to extract ${ARCHIVE}"

  trap cleanup EXIT INT TERM HUP
  TMP_DIR="$(mktemp -d)"

  info "downloading ${ARCHIVE} (${VERSION}) from ${REPO}"
  download_file "${ARCHIVE_URL}" "${TMP_DIR}/${ARCHIVE}"
  download_file "${CHECKSUMS_URL}" "${TMP_DIR}/SHA256SUMS"

  expected_sha="$(lookup_checksum "${TMP_DIR}/SHA256SUMS" "${ARCHIVE}")" \
    || die "no checksum entry for ${ARCHIVE} in SHA256SUMS (fail-closed)"
  actual_sha="$(sha256_file "${TMP_DIR}/${ARCHIVE}")"

  if [ -z "${expected_sha}" ] || [ "${expected_sha}" != "${actual_sha}" ]; then
    die "SHA-256 mismatch for ${ARCHIVE}: expected ${expected_sha:-<empty>}, got ${actual_sha:-<empty>}"
  fi
  info "verified SHA-256: ${actual_sha}"

  tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "${TMP_DIR}"
  [ -f "${TMP_DIR}/zerollama" ] || die "archive ${ARCHIVE} did not contain zerollama binary"

  mkdir -p "${INSTALL_DIR}"
  [ -w "${INSTALL_DIR}" ] || die "install directory ${INSTALL_DIR} is not writable"

  if command -v install >/dev/null 2>&1; then
    install -m 0755 "${TMP_DIR}/zerollama" "${DEST_BIN}"
  else
    cp "${TMP_DIR}/zerollama" "${DEST_BIN}"
    chmod 0755 "${DEST_BIN}"
  fi

  info "installed ${DEST_BIN}"
  "${DEST_BIN}" --version 2>&1 | head -n 1 || true

  case ":${PATH:-}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
      printf '\nNote: %s is not currently on your PATH. Add it with:\n' "${INSTALL_DIR}"
      printf '  export PATH="%s:$PATH"\n' "${INSTALL_DIR}"
      ;;
  esac

  cat <<'EOF'

Quick start:
  zerollama config init          # create starter ~/.zerollama/config.yaml
  zerollama doctor               # inspect environment, GPU/runtime, and health
  zerollama serve --profile agent # start server with agent-tuned defaults
EOF
}

main "$@"
