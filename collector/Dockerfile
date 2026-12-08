ARG BASE_IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73
FROM ${BASE_IMAGE}

ARG BASE_IMAGE
ARG BASE_SGLANG_REV=6c383e7e85130cc1702a2050bd26aa87f5926f59
ARG SGLANG_REPO=https://github.com/pbkowalski/sglang.git
ARG SGLANG_BRANCH=collector_261208_amazon_ergo_fused_finalizer
ARG SGLANG_REV=9ed60e583b5493bc9ad32f25ad25c9d81fa27cf0
ARG AITER_REV=09497204a230a265b419f27965563ed5325c9562
ARG TRITON_REV=b7ddcf86c095de79527ba3098503e73158bb94bd
ARG ERGO_CORE_PR=https://github.com/sgl-project/sglang/pull/54692
ARG ERGO_CORE_STACK_REV=a8bece21d97f93d5c1b860f8c4032c4ebb0a6f2e
ARG ERGO_EP_PR=https://github.com/sgl-project/sglang/pull/54787
ARG ERGO_EP_REV=51a9982ed99d73f1e51abd06aeb153b3a3dc7533
ARG ERGO_AMD_PR=https://github.com/sgl-project/sglang/pull/54790
ARG ERGO_AMD_REV=506976e295cfa16f61c1b6d859dfbd35f64506e3
ARG FUSED_FINALIZER_REV=9ed60e583b5493bc9ad32f25ad25c9d81fa27cf0

LABEL ai.amd.base_image="${BASE_IMAGE}" \
      ai.amd.sglang="${SGLANG_REV}" \
      ai.amd.aiter="${AITER_REV}" \
      ai.amd.triton="${TRITON_REV}" \
      ai.amd.sglang_prs="${ERGO_CORE_PR}@${ERGO_CORE_STACK_REV},${ERGO_EP_PR}@${ERGO_EP_REV},${ERGO_AMD_PR}@${ERGO_AMD_REV}" \
      ai.amd.ergo_finalizer="${FUSED_FINALIZER_REV}"

RUN set -eux; \
    git config --global --add safe.directory '*'; \
    test "$(git -C /sgl-workspace/sglang rev-parse HEAD)" = "${BASE_SGLANG_REV}"; \
    test "$(git -C /sgl-workspace/aiter rev-parse HEAD)" = "${AITER_REV}"; \
    test "${TRITON_COMMIT}" = "${TRITON_REV}"; \
    rm -rf /sgl-workspace/sglang; \
    git clone --branch "${SGLANG_BRANCH}" "${SGLANG_REPO}" /sgl-workspace/sglang; \
    git -C /sgl-workspace/sglang checkout -f "${SGLANG_REV}"; \
    test "$(git -C /sgl-workspace/sglang rev-parse HEAD)" = "${SGLANG_REV}"; \
    grep -q '^class ErgoForCausalLM' /sgl-workspace/sglang/python/sglang/srt/models/ergo.py; \
    grep -q 'get_moe_runner_backend().is_aiter()' /sgl-workspace/sglang/python/sglang/srt/models/ergo.py; \
    grep -q '^    \"relu2\": \"Relu2\",' /sgl-workspace/sglang/python/sglang/srt/layers/moe/moe_runner/aiter.py; \
    grep -q '^def _expert_rmsnorm_weighted_sum_kernel(' /sgl-workspace/sglang/python/sglang/kernels/ops/moe/ep_moe_kernels.py; \
    python3 -c "from sglang.srt.models.ergo import ErgoForCausalLM; print(ErgoForCausalLM)"; \
    mkdir -p /etc/sglang-build; \
    { \
      echo "base_image=${BASE_IMAGE}"; \
      echo "sglang_base=${BASE_SGLANG_REV}"; \
      echo "sglang=${SGLANG_REV}"; \
      echo "aiter=${AITER_REV}"; \
      echo "triton=${TRITON_REV}"; \
      echo "ergo_core=${ERGO_CORE_STACK_REV}"; \
      echo "ergo_ep=${ERGO_EP_REV}"; \
      echo "ergo_amd=${ERGO_AMD_REV}"; \
      echo "ergo_fused_finalizer=${FUSED_FINALIZER_REV}"; \
    } > /etc/sglang-build/manifest.txt; \
    cat /etc/sglang-build/manifest.txt; \
    python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt
