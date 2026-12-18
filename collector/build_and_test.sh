#!/usr/bin/env bash
set -euo pipefail

repo=$(dirname "$(realpath "${BASH_SOURCE[0]}")")/..
rev=$(git -C "$repo" rev-parse HEAD)
branch=collector_261218_nemochonk_mi355x
image=${NEMOCHONK_IMAGE:-amdsiloai/sglang-private:$branch}
test_gpu=${NEMOCHONK_TEST_GPU:-0}

export DOCKER_CONFIG=${DOCKER_CONFIG:-$HOME/.docker-anon}
docker build --network=host --progress=plain \
    --build-arg "SGLANG_BRANCH=$branch" --build-arg "SGLANG_REV=$rev" \
    -t "$image" "$repo/collector"

docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
    --ipc host -e "ROCR_VISIBLE_DEVICES=$test_gpu" \
    "$image" bash /sgl-workspace/nemochonk/collector/check_gfx950.sh

cache=/shared_nfs/huggingface/hub
model=mistralai/NemoChonk-Flash-422B-A24B-Preview
snapshot=bc99044e7a0f40f04f349437a65aa4d4677124fc
if [[ -r "$cache/models--${model/\//--}/snapshots/$snapshot/tekken.json" ]]; then
    docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
        -e "ROCR_VISIBLE_DEVICES=$test_gpu" -e HF_HUB_OFFLINE=1 \
        -v "$cache:/root/.cache/huggingface/hub:ro" \
        "$image" python3 -c '
import sys
from sglang.srt.hf_transformers.processor import get_processor
p = get_processor(sys.argv[1], tokenizer_mode="mistral", revision=sys.argv[2])
assert type(p).__name__ == "PixtralProcessor"
assert p.spatial_merge_size == 2
' "$model" "$snapshot"
fi
