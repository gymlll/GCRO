#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
EXPERIMENT_ROOT="${GCRO_EXPERIMENT_ROOT:-/data/gaiyiming/gcro_tcss_revision_20260905}"
VENDOR_DIR="${GCRO_VENDOR_DIR:-${EXPERIMENT_ROOT}/vendor/official}"

mkdir -p "${VENDOR_DIR}"

fetch_exact() {
  local name="$1"
  local repository="$2"
  local ref="$3"
  local expected_commit="$4"
  local destination="${VENDOR_DIR}/${name}"

  if [[ -e "${destination}" ]]; then
    if [[ ! -e "${destination}/.git" ]] || \
      [[ "$(git -C "${destination}" rev-parse --is-inside-work-tree 2>/dev/null || true)" != "true" ]]; then
      echo "Refusing to overwrite non-git path: ${destination}" >&2
      return 1
    fi
    local existing_commit
    existing_commit="$(git -C "${destination}" rev-parse HEAD)"
    if [[ "${existing_commit}" != "${expected_commit}" ]]; then
      echo "Existing ${name} checkout has ${existing_commit}, expected ${expected_commit}." >&2
      echo "Inspect or move it manually; this script never resets existing worktrees." >&2
      return 1
    fi
    if [[ -n "$(git -C "${destination}" status --porcelain --untracked-files=all)" ]]; then
      echo "Existing ${name} checkout is dirty; inspect or clean it manually." >&2
      return 1
    fi
    echo "Verified existing ${name} at ${expected_commit}"
    return 0
  fi

  git clone --filter=blob:none --no-checkout "${repository}" "${destination}"
  git -C "${destination}" fetch --depth 1 origin "${ref}"
  git -C "${destination}" checkout --detach "${expected_commit}"
  local observed_commit
  observed_commit="$(git -C "${destination}" rev-parse HEAD)"
  if [[ "${observed_commit}" != "${expected_commit}" ]]; then
    echo "Commit verification failed for ${name}: ${observed_commit}" >&2
    return 1
  fi
  if [[ -n "$(git -C "${destination}" status --porcelain --untracked-files=all)" ]]; then
    echo "Fresh ${name} checkout is unexpectedly dirty." >&2
    return 1
  fi
  echo "Fetched ${name} at ${expected_commit}"
}

fetch_exact \
  "graphrag" \
  "https://github.com/microsoft/graphrag.git" \
  "refs/tags/v3.1.2" \
  "243637c4eb94e34c3a5e5c7d871a725e8d6b77fc"

fetch_exact \
  "lightrag" \
  "https://github.com/HKUDS/LightRAG.git" \
  "refs/tags/v1.5.7" \
  "28ff1b05f2ac3f3e6fa14dd2cd33656579bd0c9c"

fetch_exact \
  "tree-of-thought-llm" \
  "https://github.com/princeton-nlp/tree-of-thought-llm.git" \
  "refs/tags/v0.1.0" \
  "63c309f4a6ea67e2ce0ee6d753706f257db45c26"

fetch_exact \
  "minicheck" \
  "https://github.com/Liyan06/MiniCheck.git" \
  "b58b9fa69acbd1015ec970fa65dd752413a053d2" \
  "b58b9fa69acbd1015ec970fa65dd752413a053d2"

echo "All author-released sources under ${VENDOR_DIR} match vendor/baselines.lock.json"
