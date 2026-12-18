#!/usr/bin/env bash
set -euo pipefail

cd /sgl-workspace/nemochonk
python3 - <<'PY'
import torch

assert torch.version.hip, "This test needs ROCm."
assert torch.cuda.device_count() == 1, "Expose one MI355X GPU to this test."
arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
assert arch == "gfx950", f"This test needs gfx950, got {arch}."

from aiter.ops.triton.attention.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits

assert callable(deepgemm_fp8_paged_mqa_logits)
PY

python3 -m pytest -q \
    test/manual/test_nemotron_shortcut_gdp_rocm.py \
    test/manual/layers/moe/test_mistral5_mxfp4_gfx950.py \
    test/registered/kernels/ops/attention/test_sparse_mqa_gfx950.py \
    test/registered/kernels/ops/attention/test_sparse_mqa.py \
    test/registered/unit/multimodal/test_mistral3_bare_tekken_processor.py
