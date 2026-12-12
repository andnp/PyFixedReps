#!/bin/bash
set -e
uv sync
uv run pre-commit install -t pre-commit -t commit-msg
