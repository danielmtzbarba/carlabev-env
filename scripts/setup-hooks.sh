#!/bin/bash
set -e

uv run --locked python -m pre_commit install --hook-type pre-commit --hook-type pre-push
