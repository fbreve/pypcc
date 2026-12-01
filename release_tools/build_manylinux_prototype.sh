#!/usr/bin/env bash
set -euo pipefail

# Executed INSIDE the pinned PyPA manylinux_2_28_x86_64 image.
# Never publish wheels: only a local repaired prototype is produced.
: "${PY_ABI:?PY_ABI must be cp310-cp310 or cp312-cp312}"
case "$PY_ABI" in
  cp310-cp310|cp312-cp312) ;;
  *) echo "Unsupported prototype CPython ABI: $PY_ABI" >&2; exit 2 ;;
esac
PY="/opt/python/$PY_ABI/bin/python"
test -x "$PY"
test -d /work/native-research
test -f /work/candidate/VERSION
test "$(tr -d '\r\n' </work/candidate/VERSION)" = "1.4.0"

cd /work/native-research
"$PY" -m pip install --disable-pip-version-check --no-input \
    "Cython>=3.2,<4" "numpy>=2,<3" "setuptools>=70" wheel
"$PY" -m experiments.build_live_cython_wheel
shopt -s nullglob
original=(.cache/research_live_cython_wheel/dist/*.whl)
test "${#original[@]}" -eq 1

mkdir -p /work/manylinux-local-wheels /work/preflight-meta
auditwheel show "${original[0]}" | tee "/work/preflight-meta/$PY_ABI-auditwheel-before.txt"
auditwheel repair --plat manylinux_2_28_x86_64 --wheel-dir /work/manylinux-local-wheels "${original[0]}"
repaired=(/work/manylinux-local-wheels/*.whl)
test "${#repaired[@]}" -eq 1
auditwheel show "${repaired[0]}" | tee "/work/preflight-meta/$PY_ABI-auditwheel-after.txt"
"$PY" -c 'import sys; print("BUILDER_PYTHON", sys.version)'
printf 'MANYLINUX_REPAIR_PASS %s\n' "${repaired[0]}"
