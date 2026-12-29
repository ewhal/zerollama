#!/usr/bin/env bash
# Guard against llama.cpp pin drift across LLAMA_CPP_VERSION, LLAMA_CPP_COMMIT,
# Makefile.sync, runtime/LLAMA_CPP_PIN.md, AGENTS.md, docs/ROADMAP.md, and README.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fail=0

err() {
  echo "FAIL: $*" >&2
  fail=1
}

ok() {
  echo "OK:   $*"
}

need_file() {
  local rel="$1"
  if [[ ! -f "${ROOT}/${rel}" ]]; then
    err "missing required file: ${rel}"
    return 1
  fi
  return 0
}

need_file "LLAMA_CPP_VERSION" || exit 1
need_file "LLAMA_CPP_COMMIT" || exit 1
need_file "Makefile.sync" || exit 1
need_file "runtime/LLAMA_CPP_PIN.md" || exit 1
need_file "AGENTS.md" || exit 1
need_file "docs/ROADMAP.md" || exit 1
need_file "README.md" || exit 1

VERSION="$(tr -d '[:space:]' < "${ROOT}/LLAMA_CPP_VERSION")"
COMMIT="$(tr -d '[:space:]' < "${ROOT}/LLAMA_CPP_COMMIT")"

if [[ ! "${VERSION}" =~ ^b[0-9]+$ ]]; then
  err "LLAMA_CPP_VERSION has unexpected format: '${VERSION}' (expected b<digits>)"
fi
BUILD_NUM="${VERSION#b}"

if [[ ! "${COMMIT}" =~ ^[0-9a-fA-F]{7,40}$ ]]; then
  err "LLAMA_CPP_COMMIT has unexpected format: '${COMMIT}' (expected hex git SHA)"
fi
SHORT_COMMIT="${COMMIT:0:8}"

# --- 1. Makefile.sync ---
make_var() {
  local name="$1"
  awk -F'=' -v key="${name}" '$1 == key { print $2; exit }' "${ROOT}/Makefile.sync" | tr -d '[:space:]'
}

MF_FETCH_HEAD="$(make_var FETCH_HEAD)"
MF_BUILD_NUMBER="$(make_var BUILD_NUMBER)"
MF_FETCH_REF="$(make_var FETCH_REF)"
MF_WORKDIR="$(make_var WORKDIR)"

if [[ "${MF_FETCH_HEAD}" != "${VERSION}" ]]; then
  err "Makefile.sync FETCH_HEAD='${MF_FETCH_HEAD}' != LLAMA_CPP_VERSION='${VERSION}'"
else
  ok "Makefile.sync FETCH_HEAD=${MF_FETCH_HEAD}"
fi

if [[ "${MF_BUILD_NUMBER}" != "${BUILD_NUM}" ]]; then
  err "Makefile.sync BUILD_NUMBER='${MF_BUILD_NUMBER}' != expected '${BUILD_NUM}' (from ${VERSION})"
else
  ok "Makefile.sync BUILD_NUMBER=${MF_BUILD_NUMBER}"
fi

if [[ "${MF_FETCH_REF}" != "${COMMIT}" ]]; then
  err "Makefile.sync FETCH_REF='${MF_FETCH_REF}' != LLAMA_CPP_COMMIT='${COMMIT}'"
else
  ok "Makefile.sync FETCH_REF=${MF_FETCH_REF}"
fi

EXPECTED_WORKDIR="vendor/llama-cpp-${VERSION}"
if [[ "${MF_WORKDIR}" != "${EXPECTED_WORKDIR}" ]]; then
  err "Makefile.sync WORKDIR='${MF_WORKDIR}' != '${EXPECTED_WORKDIR}'"
else
  ok "Makefile.sync WORKDIR=${MF_WORKDIR}"
fi

# --- 2. runtime/LLAMA_CPP_PIN.md ---
if ! grep -Fq "${VERSION}" "${ROOT}/runtime/LLAMA_CPP_PIN.md"; then
  err "runtime/LLAMA_CPP_PIN.md does not mention LLAMA_CPP_VERSION (${VERSION})"
else
  ok "runtime/LLAMA_CPP_PIN.md mentions ${VERSION}"
fi

if ! grep -Fq "${COMMIT}" "${ROOT}/runtime/LLAMA_CPP_PIN.md"; then
  err "runtime/LLAMA_CPP_PIN.md does not mention LLAMA_CPP_COMMIT (${COMMIT})"
else
  ok "runtime/LLAMA_CPP_PIN.md mentions ${COMMIT}"
fi

if ! grep -Fq "${EXPECTED_WORKDIR}" "${ROOT}/runtime/LLAMA_CPP_PIN.md"; then
  err "runtime/LLAMA_CPP_PIN.md does not mention ${EXPECTED_WORKDIR}"
else
  ok "runtime/LLAMA_CPP_PIN.md mentions ${EXPECTED_WORKDIR}"
fi

# Helper: fail if a doc references vendor/llama-cpp-b<other> for a non-current pin
# (skipping lines explicitly discussing rollback or older trees).
check_no_stale_vendor_dir() {
  local rel="$1"
  local hits
  hits="$(grep -nE 'vendor/llama-cpp-b[0-9]+' "${ROOT}/${rel}" | grep -viE 'rollback|older trees' | grep -vF "vendor/llama-cpp-${VERSION}" || true)"
  if [[ -n "${hits}" ]]; then
    err "${rel} references stale vendor dir (expected vendor/llama-cpp-${VERSION}):"$'\n'"${hits}"
  else
    ok "${rel} vendor dir references match ${VERSION}"
  fi
}

# Helper: fail if a doc has a live pin line citing a bNNNNN different from VERSION
# (ignoring rollback / superseded / archived / historical notes).
check_no_stale_pin_line() {
  local rel="$1"
  local line lineno stripped tok
  local found_stale=0
  while IFS= read -r line; do
    lineno="${line%%:*}"
    content="${line#*:}"
    # Strip any trailing rollback/history clauses starting at "Rollback" / "Supersedes"
    stripped="$(printf '%s' "${content}" | sed -E 's/[Rr]ollback.*$//; s/[Ss]upersedes.*$//')"
    for tok in $(printf '%s' "${stripped}" | grep -oE '\bb[0-9]{4,5}\b' || true); do
      if [[ "${tok}" != "${VERSION}" ]]; then
        err "${rel}:${lineno} cites stale pin '${tok}' (expected '${VERSION}'): ${content}"
        found_stale=1
      fi
    done
  done < <(grep -niE '(\bpin\b|vendor/llama-cpp-b[0-9]+)' "${ROOT}/${rel}" | grep -viE 'rollback|pin-debt|l6 ladder' || true)
  if [[ "${found_stale}" -eq 0 ]]; then
    ok "${rel} has no stale live pin references"
  fi
}

# --- 3. AGENTS.md ---
AGENTS_PIN_LINE="$(grep -n '^\*\*Pin:\*\*' "${ROOT}/AGENTS.md" || true)"
if [[ -z "${AGENTS_PIN_LINE}" ]]; then
  err "AGENTS.md missing '**Pin:**' line"
else
  if ! printf '%s' "${AGENTS_PIN_LINE}" | grep -Fq "${VERSION}"; then
    err "AGENTS.md '**Pin:**' line does not cite ${VERSION}: ${AGENTS_PIN_LINE}"
  elif ! printf '%s' "${AGENTS_PIN_LINE}" | grep -Fq "${COMMIT}"; then
    err "AGENTS.md '**Pin:**' line does not cite ${COMMIT}: ${AGENTS_PIN_LINE}"
  else
    ok "AGENTS.md '**Pin:**' line matches ${VERSION} (${SHORT_COMMIT})"
  fi
fi
check_no_stale_vendor_dir "AGENTS.md"
check_no_stale_pin_line "AGENTS.md"

# --- 4. docs/ROADMAP.md ---
check_no_stale_vendor_dir "docs/ROADMAP.md"
check_no_stale_pin_line "docs/ROADMAP.md"

# --- 5. README.md ---
if ! grep -Fq "${VERSION}" "${ROOT}/README.md"; then
  err "README.md does not mention ${VERSION}"
else
  ok "README.md mentions ${VERSION}"
fi
README_VENDOR_LINE="$(grep -n '^Vendor pin:' "${ROOT}/README.md" || true)"
if [[ -n "${README_VENDOR_LINE}" ]]; then
  if ! printf '%s' "${README_VENDOR_LINE}" | grep -Fq "${VERSION}" || ! printf '%s' "${README_VENDOR_LINE}" | grep -Fq "${SHORT_COMMIT}"; then
    err "README.md 'Vendor pin:' line does not match ${SHORT_COMMIT} / ${VERSION}: ${README_VENDOR_LINE}"
  else
    ok "README.md 'Vendor pin:' matches ${SHORT_COMMIT} / ${VERSION}"
  fi
fi
check_no_stale_vendor_dir "README.md"
check_no_stale_pin_line "README.md"

if [[ "${fail}" -ne 0 ]]; then
  echo "PIN_SYNC_CHECK_FAIL" >&2
  exit 1
fi
echo "PIN_SYNC_CHECK_OK (${VERSION} @ ${SHORT_COMMIT})"
