#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="${VENV_DIR:-.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
GET_PIP_URL="${GET_PIP_URL:-https://bootstrap.pypa.io/get-pip.py}"

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv --without-pip "${VENV_DIR}"
fi

if [[ ! -x "${VENV_DIR}/bin/pip" ]]; then
  tmp_get_pip="$(mktemp)"
  trap 'rm -f "${tmp_get_pip}"' EXIT
  curl -fsSL "${GET_PIP_URL}" -o "${tmp_get_pip}"
  "${VENV_DIR}/bin/python" "${tmp_get_pip}" --disable-pip-version-check
fi
