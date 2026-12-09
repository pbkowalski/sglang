ARG BASE_IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73
FROM ${BASE_IMAGE}

ARG BASE_IMAGE
ARG BASE_SGLANG_REV=6c383e7e85130cc1702a2050bd26aa87f5926f59
ARG SGLANG_REPO=https://github.com/pbkowalski/sglang.git
ARG SGLANG_BRANCH=collector_261209_amazon_ergo_no_ahead
ARG SGLANG_REV=baab9f478c4d03543153141c9d92c38f5ca8a8bb
ARG AITER_REV=09497204a230a265b419f27965563ed5325c9562
ARG TRITON_REV=b7ddcf86c095de79527ba3098503e73158bb94bd
ARG ERGO_RUNTIME_PR=https://github.com/sgl-project/sglang/pull/56107
ARG ERGO_MODEL_PR=https://github.com/sgl-project/sglang/pull/56106
ARG ERGO_MOE_PR=https://github.com/sgl-project/sglang/pull/56093
ARG ERGO_KERNEL_PR=https://github.com/sgl-project/sglang/pull/56092
ARG MONO_REPO=https://github.com/pbkowalski/sgl-amd-mono.git
ARG MONO_BRANCH=pkowalsk/ergo-verify-tuning
ARG MONO_PR=https://github.com/sgl-project/sgl-amd-mono/pull/291
ARG MONO_REV=cd1890e11a88e408ffe1e036958d31d1be1c7a12

LABEL ai.amd.collector.branch="${SGLANG_BRANCH}" \
      ai.amd.base_image="${BASE_IMAGE}" \
      ai.amd.sglang="${SGLANG_REV}" \
      ai.amd.aiter="${AITER_REV}" \
      ai.amd.triton="${TRITON_REV}" \
      ai.amd.sglang_prs="${ERGO_RUNTIME_PR}@${SGLANG_REV},${ERGO_MODEL_PR},${ERGO_MOE_PR},${ERGO_KERNEL_PR}" \
      ai.amd.sgl_amd_mono="${MONO_PR}@${MONO_REV}" \
      ai.amd.ergo_no_ahead="${MONO_REV}"

RUN set -eux; \
    git config --global --add safe.directory '*'; \
    test "$(git -C /sgl-workspace/sglang rev-parse HEAD)" = "${BASE_SGLANG_REV}"; \
    test "$(git -C /sgl-workspace/aiter rev-parse HEAD)" = "${AITER_REV}"; \
    test "${TRITON_COMMIT}" = "${TRITON_REV}"; \
    rm -rf /sgl-workspace/sglang /sgl-workspace/sgl-amd-mono; \
    git clone --branch "${SGLANG_BRANCH}" "${SGLANG_REPO}" /sgl-workspace/sglang; \
    git -C /sgl-workspace/sglang checkout -f "${SGLANG_REV}"; \
    test "$(git -C /sgl-workspace/sglang rev-parse HEAD)" = "${SGLANG_REV}"; \
    git clone --branch "${MONO_BRANCH}" "${MONO_REPO}" /sgl-workspace/sgl-amd-mono; \
    git -C /sgl-workspace/sgl-amd-mono checkout -f "${MONO_REV}"; \
    test "$(git -C /sgl-workspace/sgl-amd-mono rev-parse HEAD)" = "${MONO_REV}"; \
    grep -q 'SGLANG_ERGO_VERIFY_QKV_DEPTH' /sgl-workspace/sgl-amd-mono/sgl_amd_mono/ergo/gfx950/swa_segment.py; \
    grep -q '^def _check_shape(' /sgl-workspace/sgl-amd-mono/sgl_amd_mono/ergo/gfx950/accept.py; \
    grep -q 'SGLANG_ERGO_GLOBAL_ATTN_SPLITS' /sgl-workspace/sgl-amd-mono/sgl_amd_mono/ergo/gfx950/global_segment.py; \
    grep -q 'SGLANG_ERGO_WARM_FRONT' /sgl-workspace/sgl-amd-mono/sgl_amd_mono/ergo/gfx950/swa_segment.py; \
    grep -q 'SGLANG_ERGO_FRONT_PRE' /sgl-workspace/sgl-amd-mono/sgl_amd_mono/ergo/gfx950/swa_segment.py; \
    grep -q 'SGLANG_ERGO_X_COPIES' /sgl-workspace/sgl-amd-mono/sgl_amd_mono/ergo/gfx950/swa_segment.py; \
    grep -q 'SGLANG_ERGO_VERIFY_QKV_AT' /sgl-workspace/sgl-amd-mono/sgl_amd_mono/ergo/gfx950/swa_segment.py; \
    grep -q 'SGLANG_ERGO_VERIFY_AHEAD' /sgl-workspace/sgl-amd-mono/sgl_amd_mono/ergo/gfx950/swa_segment.py; \
    grep -q 'SGLANG_ERGO_FRONT_AHEAD' /sgl-workspace/sglang/python/sglang/srt/models/ergo_lowb_run.py; \
    grep -q '^def expert_rmsnorm_route_sum(' /sgl-workspace/sglang/python/sglang/kernels/ops/moe/ergo.py; \
    grep -q '^class ErgoBoundary' /sgl-workspace/sglang/python/sglang/kernels/ops/communication/ergo_boundary.py; \
    test -f /sgl-workspace/sglang/python/sglang/kernels/ops/moe/ergo_wide_experts_gfx950.py; \
    test -f /sgl-workspace/sgl-amd-mono/sgl_amd_mono/ergo/gfx950/layer.py; \
    mkdir -p /etc/sglang-build; \
    { \
      echo "base_image=${BASE_IMAGE}"; \
      echo "sglang_base=${BASE_SGLANG_REV}"; \
      echo "sglang=${SGLANG_REV}"; \
      echo "aiter=${AITER_REV}"; \
      echo "triton=${TRITON_REV}"; \
      echo "sgl_amd_mono=${MONO_REV}"; \
    } > /etc/sglang-build/manifest.txt; \
    python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt

ENV PYTHONPATH=/sgl-workspace/sglang/python:/sgl-workspace/sgl-amd-mono
