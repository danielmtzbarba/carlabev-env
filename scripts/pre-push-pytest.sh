#!/bin/bash
set -e

# Inspect the push range directly so deleted and renamed code files count.
# Keep the documentation paths in sync with .github/workflows/ci.yml.
if [[ -n "${PRE_COMMIT_FROM_REF:-}" && -n "${PRE_COMMIT_TO_REF:-}" ]] &&
  git diff --quiet --no-renames "$PRE_COMMIT_FROM_REF" "$PRE_COMMIT_TO_REF" -- . \
    ':(exclude,glob)**/*.md' \
    ':(exclude)CarlaBEV/docs' \
    ':(exclude)CarlaBEV/assets/images'; then
  echo "Skipping pytest for documentation-only changes."
  exit 0
fi

exec uv run --locked python -m pytest
