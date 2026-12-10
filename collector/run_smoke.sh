#!/usr/bin/env bash
set -euo pipefail

branch=collector_261210_mimo_2.6_attlas
image=amdsiloai/sglang-private:${branch}
state=/home/pkowalsk/attlas-capture-261210
local_state=/mnt/m2m_nobackup/pkowalsk/attlas-capture-261210

docker build --network=host -t "${image}" "$(dirname "$0")"

mkdir -p "${local_state}/traces" "${local_state}/captures"
docker run --rm \
    -v "${local_state}:/state" \
    --entrypoint sh \
    "${image}" \
    -c 'rm -rf /state/traces/* /state/captures/*'

set -a
. /home/pkowalsk/inference-testing/.env
set +a

docker run --rm \
    --name mimo-attlas-capture \
    --device=/dev/dri:/dev/dri \
    --device=/dev/kfd:/dev/kfd \
    --group-add video \
    --security-opt apparmor=unconfined \
    --security-opt seccomp=unconfined \
    --ipc=host \
    --network=host \
    --shm-size=128g \
    -e DATABRICKS_HOST \
    -e DATABRICKS_TOKEN \
    -e HF_TOKEN \
    -v /shared_nfs/huggingface/hub:/root/.cache/huggingface/hub \
    -v /home/pkowalsk/inference-testing/libkineto.conf:/root/libkineto.conf:ro \
    -v "${state}/smoke.yaml:/config/smoke.yaml:ro" \
    -v "${local_state}/traces:/traces" \
    -v "${local_state}/captures:/captures" \
    --entrypoint bash \
    "${image}" \
    -lc 'inference-testing -c /config/smoke.yaml' \
    2>&1 | tee "${state}/smoke.log"
