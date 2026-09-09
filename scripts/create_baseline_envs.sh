#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
EXPERIMENT_ROOT="${GCRO_EXPERIMENT_ROOT:-/data/gaiyiming/gcro_tcss_revision_20260905}"
SOURCE_DIR="${GCRO_VENDOR_DIR:-${EXPERIMENT_ROOT}/vendor/official}"
ENV_DIR="${GCRO_BASELINE_ENV_DIR:-${EXPERIMENT_ROOT}/environment/official-baselines}"
PYTHON_311_BIN="${GCRO_PYTHON_311:-python3.11}"
PYTHON_310_BIN="${GCRO_PYTHON_310:-python3.10}"

mkdir -p "${ENV_DIR}"

require_commit() {
  local source_path="$1"
  local expected_commit="$2"
  if [[ ! -e "${source_path}/.git" ]] || \
    [[ "$(git -C "${source_path}" rev-parse --is-inside-work-tree 2>/dev/null || true)" != "true" ]]; then
    echo "Missing vendored source ${source_path}; run scripts/fetch_official_baselines.sh first." >&2
    return 1
  fi
  local observed_commit
  observed_commit="$(git -C "${source_path}" rev-parse HEAD)"
  if [[ "${observed_commit}" != "${expected_commit}" ]]; then
    echo "Source mismatch at ${source_path}: ${observed_commit} != ${expected_commit}" >&2
    return 1
  fi
  if [[ -n "$(git -C "${source_path}" status --porcelain --untracked-files=all)" ]]; then
    echo "Vendored source is dirty at ${source_path}; refusing a non-reproducible install." >&2
    return 1
  fi
}

ensure_env() {
  local python_bin="$1"
  local environment_name="$2"
  local environment_path="${ENV_DIR}/${environment_name}"
  if [[ ! -x "${environment_path}/bin/python" ]]; then
    "${python_bin}" -m venv "${environment_path}"
  fi
  "${environment_path}/bin/python" -m pip --version >/dev/null
}

require_commit \
  "${SOURCE_DIR}/graphrag" \
  "243637c4eb94e34c3a5e5c7d871a725e8d6b77fc"
require_commit \
  "${SOURCE_DIR}/lightrag" \
  "28ff1b05f2ac3f3e6fa14dd2cd33656579bd0c9c"
require_commit \
  "${SOURCE_DIR}/tree-of-thought-llm" \
  "63c309f4a6ea67e2ce0ee6d753706f257db45c26"
require_commit \
  "${SOURCE_DIR}/minicheck" \
  "b58b9fa69acbd1015ec970fa65dd752413a053d2"

ensure_env "${PYTHON_311_BIN}" "graphrag-3.1.2"
"${ENV_DIR}/graphrag-3.1.2/bin/python" -m pip install \
  "${SOURCE_DIR}/graphrag/packages/graphrag"
"${ENV_DIR}/graphrag-3.1.2/bin/python" -m pip freeze \
  > "${ENV_DIR}/graphrag-3.1.2/environment.freeze.txt"

ensure_env "${PYTHON_311_BIN}" "lightrag-1.5.7"
"${ENV_DIR}/lightrag-1.5.7/bin/python" -m pip install \
  "${SOURCE_DIR}/lightrag[api]"
"${ENV_DIR}/lightrag-1.5.7/bin/python" -m pip freeze \
  > "${ENV_DIR}/lightrag-1.5.7/environment.freeze.txt"

ensure_env "${PYTHON_310_BIN}" "tot-0.1.0-legacy"
"${ENV_DIR}/tot-0.1.0-legacy/bin/python" -m pip install \
  -r "${SOURCE_DIR}/tree-of-thought-llm/requirements.txt"
"${ENV_DIR}/tot-0.1.0-legacy/bin/python" -m pip install --no-deps \
  "${SOURCE_DIR}/tree-of-thought-llm"
"${ENV_DIR}/tot-0.1.0-legacy/bin/python" -m pip freeze \
  > "${ENV_DIR}/tot-0.1.0-legacy/environment.freeze.txt"

ensure_env "${PYTHON_310_BIN}" "minicheck-b58b9fa"
if [[ "${GCRO_MINICHECK_WITH_VLLM:-0}" == "1" ]]; then
  "${ENV_DIR}/minicheck-b58b9fa/bin/python" -m pip install \
    "${SOURCE_DIR}/minicheck[llm]"
else
  "${ENV_DIR}/minicheck-b58b9fa/bin/python" -m pip install \
    "${SOURCE_DIR}/minicheck"
fi
"${ENV_DIR}/minicheck-b58b9fa/bin/python" -m pip install -e "${PROJECT_DIR}"
"${ENV_DIR}/minicheck-b58b9fa/bin/python" -m pip freeze \
  > "${ENV_DIR}/minicheck-b58b9fa/environment.freeze.txt"

echo "Created isolated environments under ${ENV_DIR}"
echo "No model weights or NLTK data were downloaded by this script explicitly."
