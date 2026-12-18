#!/usr/bin/env bash
set -euo pipefail

repo=$(dirname "$(realpath "${BASH_SOURCE[0]}")")/..
rev=$(git -C "$repo" rev-parse HEAD)
branch=collector_261218_nemochonk_mi355x
image="amdsiloai/sglang-private:$branch"

export DOCKER_CONFIG=${DOCKER_CONFIG:-$HOME/.docker-anon}
docker build --network=host --progress=plain \
    --build-arg "SGLANG_BRANCH=$branch" --build-arg "SGLANG_REV=$rev" \
    -t "$image" "$repo/collector"

docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
    --ipc host -e ROCR_VISIBLE_DEVICES=0 \
    "$image" bash /sgl-workspace/nemochonk/collector/check_gfx950.sh
