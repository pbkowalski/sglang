#!/usr/bin/env bash
set -euo pipefail

root="$HOME/oob/nemochonk"
repo=$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]}")")")
[[ "$(dirname "$repo")" == "$root" ]]
job=${SLURM_JOB_ID:?Run inside a Crusoe allocation}
ct="${USER:0:8}-nemochonk-$job-inference-testing-amd-1"
cache=/shared_nfs/huggingface/hub
model=models--mistralai--NemoChonk-Flash-422B-A24B-Preview
snapshot=snapshots/bc99044e7a0f40f04f349437a65aa4d4677124fc
local_cache=/mnt/m2m_nobackup/$USER/nemochonk-hf/hub
if [[ -r "$local_cache/$model/$snapshot/tekken.json" ]]; then cache=$local_cache; fi
shopt -s nullglob
weights=("$cache/$model/$snapshot/"*.safetensors)
[[ ${#weights[@]} == 13 && -r "$cache/$model/$snapshot/tekken.json" ]]

pids=$(rocm-smi --showpids)
printf '%s\n' "$pids"
[[ "$pids" == *"No KFD PIDs currently running"* ]]
[[ -z "$(ss -H -ltn 'sport = :18080')" ]]
docker inspect --format '{{.State.Running}}' "$ct" | awk '$0=="true"{yes=1} END{exit !yes}'

mkdir -p "$root/logs"
log="$root/logs/smoke-$job-$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash -c '
    docker exec -e "HOST_HF_HUB_CACHE=$1" -e MLFLOW_ENABLE_DB_SDK=false "$2" \
        inference-testing -c "$3"
    rc=$?
    printf "\nITT exit: %s\n" "$rc"
    exit "$rc"
' _ "$cache" "$ct" "/app/repos/${repo##*/}/collector/itt_smoke.yaml" \
    > "$log" 2>&1 < /dev/null &
printf 'ITT PID: %s\nITT log: %s\n' "$!" "$log"
