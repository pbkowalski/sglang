FROM vllm/vllm-openai-rocm@sha256:fa6a0f2be0cde031fd4969c6df9538cc35804bcb0de27a9e4c4587aff61a566d

ARG VLLM_REV=3d4a881807c1b9823d5b8a194482c058f55037b4
LABEL ai.amd.vllm="${VLLM_REV}"

RUN set -eux; \
    git init /opt/nemochonk-vllm; \
    git -C /opt/nemochonk-vllm fetch --depth 1 \
        https://github.com/vllm-project/vllm.git "${VLLM_REV}"; \
    git -C /opt/nemochonk-vllm checkout --detach FETCH_HEAD; \
    test "$(git -C /opt/nemochonk-vllm rev-parse HEAD)" = "${VLLM_REV}"; \
    ln -s "$(python3 -c 'import importlib.util; print(importlib.util.find_spec("vllm").submodule_search_locations[0])')" \
        /opt/nemochonk-vllm/vllm-runtime; \
    for extension in /opt/nemochonk-vllm/vllm-runtime/*.so; do \
        ln -s "$extension" /opt/nemochonk-vllm/vllm/; \
    done; \
    python3 -m pip install --no-cache-dir 'mistral-common[image]==2.0.0rc1'

ENV PYTHONPATH="/opt/nemochonk-vllm"
