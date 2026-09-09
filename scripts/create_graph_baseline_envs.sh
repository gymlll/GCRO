#!/usr/bin/env bash
set -euo pipefail

# Install only the two graph baselines needed by the official workers.  All mutable
# environment/cache/build data defaults to /data; no model is loaded or called.
EXPERIMENT_ROOT="${GCRO_EXPERIMENT_ROOT:-/data/gaiyiming/gcro_tcss_revision_20260905}"
SOURCE_ROOT="${GCRO_VENDOR_DIR:-${EXPERIMENT_ROOT}/vendor/official}"
ENV_ROOT="${GCRO_BASELINE_ENV_DIR:-${EXPERIMENT_ROOT}/environment/official-baselines}"
PYTHON_311="${GCRO_PYTHON_311:-python3.11}"
PIP_CACHE_ROOT="${GCRO_BASELINE_PIP_CACHE:-${EXPERIMENT_ROOT}/environment/pip-cache}"
BUILD_TMP_ROOT="${GCRO_BASELINE_BUILD_TMP:-${EXPERIMENT_ROOT}/tmp/official-baseline-build}"
RUNTIME_TMP_ROOT="${GCRO_BASELINE_RUNTIME_TMP:-${EXPERIMENT_ROOT}/tmp/official-baseline-runtime}"
RUNTIME_CACHE_ROOT="${GCRO_BASELINE_RUNTIME_CACHE:-${EXPERIMENT_ROOT}/environment/official-baseline-runtime-cache}"

mkdir -p \
  "${ENV_ROOT}" \
  "${PIP_CACHE_ROOT}" \
  "${BUILD_TMP_ROOT}" \
  "${RUNTIME_TMP_ROOT}" \
  "${RUNTIME_CACHE_ROOT}/tiktoken" \
  "${RUNTIME_CACHE_ROOT}/xdg"

verify_source() {
  local source_path="$1"
  local expected_commit="$2"
  local observed_commit
  observed_commit="$(git -C "${source_path}" rev-parse HEAD)"
  if [[ "${observed_commit}" != "${expected_commit}" ]]; then
    echo "Source mismatch at ${source_path}: ${observed_commit} != ${expected_commit}" >&2
    return 1
  fi
  if [[ -n "$(git -C "${source_path}" status --porcelain --untracked-files=all)" ]]; then
    echo "Pinned source is dirty at ${source_path}; refusing install." >&2
    return 1
  fi
}

create_environment() {
  local name="$1"
  local source_path="$2"
  local environment_path="${ENV_ROOT}/${name}"
  if [[ ! -x "${environment_path}/bin/python" ]]; then
    "${PYTHON_311}" -m venv "${environment_path}"
  fi
  PIP_CACHE_DIR="${PIP_CACHE_ROOT}" TMPDIR="${BUILD_TMP_ROOT}" \
    "${environment_path}/bin/python" -m pip install "${source_path}"
  "${environment_path}/bin/python" -m pip freeze \
    > "${environment_path}/environment.freeze.txt"
}

verify_source \
  "${SOURCE_ROOT}/graphrag" \
  "243637c4eb94e34c3a5e5c7d871a725e8d6b77fc"
verify_source \
  "${SOURCE_ROOT}/lightrag" \
  "28ff1b05f2ac3f3e6fa14dd2cd33656579bd0c9c"

create_environment \
  "graphrag-3.1.2" \
  "${SOURCE_ROOT}/graphrag/packages/graphrag"
create_environment \
  "lightrag-1.5.7" \
  "${SOURCE_ROOT}/lightrag"

echo "Graph baseline environments created under ${ENV_ROOT}"
