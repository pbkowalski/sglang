ARG BASE_IMAGE=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
FROM ${BASE_IMAGE}

ARG BASE_IMAGE
ARG SGLANG_REPO=https://github.com/pbkowalski/sglang.git
ARG SGLANG_BRANCH=collector_261210_mimo_2.6_attlas
ARG SGLANG_DIR=/sgl-workspace/sglang
ARG SGLANG_REV=d0a414fe9a68d48d24bf34f013fbb70752c060f9
ARG SGLANG_EXTRAS=auto
ARG SGL_EVAL_VERSION=0.1.2
ARG AITER_DIR=/sgl-workspace/aiter
ARG AITER_REPO=https://github.com/ROCm/aiter.git
ARG AITER_REV=3b93c8a38b165e450a4a42cffca6bfecae2ea227
ARG AITER_PR8115_HEAD=742e3edd20f3ca6b544f4ddc52622bff7afa7380
ARG AITER_PR8388_HEAD=e93cb92ff28287c5974fb716c19a5b321a9848bf
ARG AITER_USE_SYSTEM_TRITON=1
ARG EXPECT_TRITON=3.8.0+git4cff872c.rocm10.0.0
ARG ITT_REV=65de914284df27c78673731743a584d935e6eb7a

ENV GPU_ARCHS=gfx950
ENV PYTORCH_ROCM_ARCH=gfx950
ENV AMDGPU_TARGETS=gfx950
ENV PATH="/root/.cargo/bin:${PATH}"
ENV CARGO_BUILD_JOBS=4

WORKDIR /sgl-workspace

RUN set -eu; \
    got="$(python3 -m pip show triton 2>/dev/null | sed -n 's/^Version: //p')"; \
    echo "base image triton: ${got:-none}"; \
    if [ "${got}" != "${EXPECT_TRITON}" ]; then \
        echo "ERROR: expected Triton ${EXPECT_TRITON}, got ${got:-none}" >&2; \
        exit 1; \
    fi

RUN set -eu; \
    if ! command -v cargo >/dev/null 2>&1; then \
        curl --proto '=https' --tlsv1.2 --retry 5 --retry-delay 3 \
            --retry-all-errors -sSf https://sh.rustup.rs | sh -s -- -y; \
    fi; \
    cargo --version

RUN set -eu; \
    git config --global --add safe.directory '*'; \
    python3 -m pip uninstall -y sglang sgl-kernel sgl_kernel 2>/dev/null || true; \
    rm -rf "${SGLANG_DIR}"; \
    git clone --filter=blob:none --branch "${SGLANG_BRANCH}" \
        "${SGLANG_REPO}" "${SGLANG_DIR}"; \
    cd "${SGLANG_DIR}"; \
    git checkout --detach "${SGLANG_REV}"; \
    test "$(git rev-parse HEAD)" = "$(git rev-parse "${SGLANG_REV}")"

RUN set -eu; \
    if [ -d "${SGLANG_DIR}/sgl-kernel" ]; then \
        KERNEL_DIR="${SGLANG_DIR}/sgl-kernel"; \
    else \
        KERNEL_DIR="${SGLANG_DIR}/python/sglang/kernels/aot"; \
    fi; \
    cd "${KERNEL_DIR}"; \
    if [ -f pyproject_rocm.toml ]; then \
        rm -f pyproject.toml; \
        mv pyproject_rocm.toml pyproject.toml; \
    fi; \
    AMDGPU_TARGET="${GPU_ARCHS}" python3 setup_rocm.py install

RUN set -eu; \
    cd "${SGLANG_DIR}"; \
    python3 -m pip list --format=freeze | grep -E '^(torch|triton)' > /tmp/constraints.txt; \
    if [ "${SGLANG_EXTRAS}" = "auto" ]; then \
        TORCH_MM="$(python3 -c 'import torch; print(".".join(torch.__version__.split(".")[:2]))')"; \
        case "${TORCH_MM}" in \
            2.9|2.10|2.11) EXTRAS=all_hip ;; \
            *) EXTRAS=all_hip_rocm724 ;; \
        esac; \
    else \
        EXTRAS="${SGLANG_EXTRAS}"; \
    fi; \
    rm -f python/pyproject.toml; \
    mv python/pyproject_other.toml python/pyproject.toml; \
    python3 -m pip install --no-cache-dir -c /tmp/constraints.txt -e "python[${EXTRAS}]"; \
    python3 -m pip install --no-cache-dir -c /tmp/constraints.txt "sgl-eval==${SGL_EVAL_VERSION}"; \
    python3 -c "import torch; assert torch.version.hip"

COPY aiter_setup.sh aiter_pr8115.patch aiter_pr8388.patch /tmp/
RUN bash /tmp/aiter_setup.sh

COPY *.whl /tmp/
RUN set -eu; \
    python3 -m pip install --upgrade "pip>=26.3"; \
    python3 -m pip install --no-cache-dir \
        /tmp/inference_testing-2.12.0-py3-none-any.whl \
        /tmp/tigertron_profiling_view-2.1.2-py3-none-any.whl \
        /tmp/tracelens_internal-0.2.0.20260922+g4ac05e24-py3-none-any.whl; \
    python3 -m pip install --no-cache-dir --no-deps /tmp/aiter_stubs-0.1.0+g7b94e4f-py3-none-any.whl; \
    inference-testing --help >/dev/null; \
    aiter-stubs --help >/dev/null

RUN set -eu; \
    cd "${SGLANG_DIR}"; \
    grep -q "from aiter.ops.unified_attention import unified_attention" \
        python/sglang/srt/layers/attention/aiter_backend.py; \
    grep -q "v_head_size" python/sglang/kernels/ops/kvcache/cache_ops.py

LABEL org.opencontainers.image.base.name="${BASE_IMAGE}" \
      ai.amd.sglang.repo="${SGLANG_REPO}" \
      ai.amd.sglang.branch="${SGLANG_BRANCH}" \
      ai.amd.sglang.commit="${SGLANG_REV}" \
      ai.amd.aiter.repo="${AITER_REPO}" \
      ai.amd.aiter.commit="${AITER_REV}" \
      ai.amd.aiter.pr8115="${AITER_PR8115_HEAD}" \
      ai.amd.aiter.pr8388="${AITER_PR8388_HEAD}" \
      ai.amd.itt.commit="${ITT_REV}" \
      ai.amd.collector.pushed="false"

RUN python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt

WORKDIR /sgl-workspace/sglang
