#!/usr/bin/env bash
set -eu

python3 -m pip uninstall -y amd-aiter
rm -rf "${AITER_DIR}"
git clone --branch main --recursive "${AITER_REPO}" "${AITER_DIR}"
cd "${AITER_DIR}"
git checkout --detach "${AITER_REV}"
test "$(git rev-parse HEAD)" = "${AITER_REV}"
git submodule sync --recursive
git submodule update --init --recursive

git apply --check /tmp/aiter_pr8115.patch
git apply /tmp/aiter_pr8115.patch
git apply --check /tmp/aiter_pr8388.patch
git apply /tmp/aiter_pr8388.patch
git diff --check

test -f aiter/ops/flydsl/unified_attention_bf16.py
test -f aiter/ops/flydsl/kernels/blockscale_8wave/plan.py
test -f aiter/configs/model_configs/a8w8_blockscale_bpreshuffle_tuned_gemm_mimo.csv
test ! -e aiter/configs/model_configs/a8w8_blockscale_tuned_gemm_mimo.csv

rm -rf aiter/jit/build aiter/jit/__pycache__
rm -f aiter/jit/*.so
triton_before="$(python3 -m pip list --format=freeze | grep -iE '^(triton|triton-kernels)==' | sort || true)"
python3 -m pip install --no-cache-dir -c /tmp/constraints.txt -r requirements.txt
AITER_USE_SYSTEM_TRITON="${AITER_USE_SYSTEM_TRITON}" AITER_REBUILD=1 python3 setup.py develop
triton_after="$(python3 -m pip list --format=freeze | grep -iE '^(triton|triton-kernels)==' | sort || true)"
if [ "${triton_before}" != "${triton_after}" ]; then
    echo "ERROR: the AITER build changed Triton" >&2
    exit 1
fi

python3 - <<'PY'
from aiter.ops.unified_attention import unified_attention
from aiter.ops.flydsl.gemm_a8w8_blockscale import run_gemm_a8w8_blockscale

assert callable(unified_attention)
assert callable(run_gemm_a8w8_blockscale)
PY
