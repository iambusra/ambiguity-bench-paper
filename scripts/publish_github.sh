#!/usr/bin/env bash
# Create the new private companion repository and push the validated commit.
set -euo pipefail

repo="${1:-iambusra/ambiguity-bench-paper}"
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

command -v gh >/dev/null
python3 "$root/scripts/check_release.py"
git -C "$root" rev-parse --verify HEAD >/dev/null
if [[ -n "$(git -C "$root" status --porcelain)" ]]; then
  echo 'Commit the reviewed source changes before publishing.' >&2
  exit 1
fi
if git -C "$root" remote get-url origin >/dev/null 2>&1; then
  echo 'An origin remote already exists; inspect it before publishing.' >&2
  exit 1
fi
# Authentication/network errors stop here, before repository creation.
gh api user --jq '.login' >/dev/null
gh repo create "$repo" --private --source "$root" --remote origin --push \
  --description 'Ambiguity-Bench paper companion: construction, collection, validation, evaluation and reproducibility code; dataset hosted separately.'
