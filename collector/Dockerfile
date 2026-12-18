ARG BASE_IMAGE=rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261217@sha256:911c6f5bb867df2fed3f5fdde8c01883cedf4a753b1ec77475c38b33170adacf
FROM ${BASE_IMAGE}

ARG BASE_IMAGE
ARG SGLANG_BRANCH=collector_261218_nemochonk_mi355x
ARG SGLANG_REV
ARG AITER_REV=09497204a230a265b419f27965563ed5325c9562
ARG TRITON_REV=b7ddcf86c095de79527ba3098503e73158bb94bd
ARG MISTRAL_COMMON_VERSION=2.0.0rc1
LABEL ai.amd.base_image="${BASE_IMAGE}" \
      ai.amd.sglang="${SGLANG_REV}" \
      ai.amd.aiter="${AITER_REV}" \
      ai.amd.triton="${TRITON_REV}" \
      ai.amd.mistral_common="${MISTRAL_COMMON_VERSION}" \
      ai.amd.collector.branch="${SGLANG_BRANCH}"

RUN set -eux; \
    test "${#SGLANG_REV}" -eq 40; \
    test "${TRITON_COMMIT}" = "${TRITON_REV}"; \
    test "$(git -C /sgl-workspace/aiter rev-parse HEAD)" = "${AITER_REV}"; \
    git init /sgl-workspace/nemochonk; \
    git -C /sgl-workspace/nemochonk fetch --depth 1 \
        https://github.com/pbkowalski/sglang.git "${SGLANG_REV}"; \
    git -C /sgl-workspace/nemochonk checkout --detach FETCH_HEAD; \
    test "$(git -C /sgl-workspace/nemochonk rev-parse HEAD)" = "${SGLANG_REV}"; \
    python3 -m pip install --no-cache-dir "mistral-common[image]==${MISTRAL_COMMON_VERSION}"; \
    python3 -m pip list --format=freeze > /sgl-workspace/pip_freeze.txt

ENV PYTHONPATH="/sgl-workspace/nemochonk/python"
RUN python3 -c 'import torch, sglang, mistral_common; assert torch.version.hip; assert sglang.__file__.startswith("/sgl-workspace/nemochonk/")'
