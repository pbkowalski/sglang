#!/usr/bin/env bash
set -euo pipefail

dir=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
export DOCKER_CONFIG=${DOCKER_CONFIG:-$HOME/.docker-anon}
docker build --network=host --progress=plain -f "$dir/vllm.Dockerfile" \
    -t nemochonk-vllm-ref:3d4a8818 "$dir"
