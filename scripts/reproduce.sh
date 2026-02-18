#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/full.yaml}"
make all CONFIG="${CONFIG}"
