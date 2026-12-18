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

mkdir -p "$root/logs"
if [[ $# == 0 ]]; then
    entry=${BASH_SOURCE[0]##*/}
    case "$entry" in
        *-nemochonk-prepare-feature-*.sh)
            arm=${entry#*-nemochonk-prepare-feature-}; set -- prepare-feature "${arm%.sh}"
            ;;
        *-nemochonk-feature-*.sh)
            arm=${entry#*-nemochonk-feature-}; set -- feature "${arm%.sh}"
            ;;
        *-nemochonk-eval.sh) set -- eval ;;
    esac
fi
mode=${1:-smoke}
cfgs=("/app/repos/${repo##*/}/collector/itt_smoke.yaml")
port=18080
if [[ "$mode" == prepare-eval || "$mode" == eval ]]; then
    arms=("${@:2}")
    if [[ ${#arms[@]} == 0 ]]; then arms=(sglang vllm); fi
    cfgs=()
    port=18081
    for arm in "${arms[@]}"; do
        [[ "$arm" == sglang || "$arm" == vllm ]]
        cfg="gsm8k-$job-$arm.yaml"
        if [[ "$mode" == eval ]]; then
            [[ -s "$root/logs/$cfg" ]]
            cfgs+=("/app/repos/logs/$cfg")
            continue
        fi
        image=nemochonk-sglang:9092294fe2
        override=()
        if [[ "$arm" == sglang ]]; then override=(--image "$image"); fi
        docker run --rm -v "$repo/collector:/recipe:ro" -v "$cache:/cache:ro" \
            "$image" python3 /recipe/itt_eager_compare.py \
            "$arm" "/cache/$model/$snapshot/tekken.json" --gsm8k "${override[@]}" \
            > "$root/logs/$cfg.tmp"
        mv "$root/logs/$cfg.tmp" "$root/logs/$cfg"
        printf 'ITT config: %s\n' "$root/logs/$cfg"
    done
    if [[ "$mode" == prepare-eval ]]; then exit; fi
elif [[ "$mode" == prepare-feature || "$mode" == feature ]]; then
    arm=${2:?Select 250k, 500k, 500k-bf16, 500k-vllm, 900k, or chat}
    [[ "$arm" =~ ^(250k|500k|500k-bf16|500k-vllm|900k|chat)$ ]]
    cfg="feature-$job-$arm.yaml"
    if [[ "$mode" == prepare-feature ]]; then
        image=nemochonk-sglang:9092294fe2
        published=amdsiloai/sglang-private@sha256:1ac328c44c6250262172a7ad60b5f0c003991d72728577c8ca728fa5fd7e3b4e
        [[ "$(docker image inspect --format '{{.Id}}' "$image")" == \
           "$(docker image inspect --format '{{.Id}}' "$published")" ]]
        docker run --rm -v "$repo/collector:/recipe:ro" -v "$cache:/cache:ro" \
            "$image" python3 /recipe/itt_feature_checks.py \
            "$arm" "/cache/$model/$snapshot/tekken.json" --image "$image" \
            > "$root/logs/$cfg.tmp"
        mv "$root/logs/$cfg.tmp" "$root/logs/$cfg"
        printf 'ITT config: %s\n' "$root/logs/$cfg"
        exit
    fi
    [[ -s "$root/logs/$cfg" ]]
    cfgs=("/app/repos/logs/$cfg")
elif [[ "$mode" == prepare ]]; then
    image=amdsiloai/sglang-private:collector_261218_nemochonk_mi355x
    docker image inspect nemochonk-vllm-ref:3d4a8818 >/dev/null
    arms=(sglang vllm sglang-fp8 sglang-graph)
    if docker image inspect nemochonk-sglang:mtp >/dev/null 2>&1; then
        arms+=(sglang-mtp)
    fi
    for arm in "${arms[@]}"; do
        override=()
        case "$arm" in
            sglang-graph) override=(--image nemochonk-sglang:9092294fe2) ;;
            sglang-mtp)
                rev=$(docker image inspect --format '{{ index .Config.Labels "ai.amd.sglang" }}' \
                    nemochonk-sglang:mtp)
                [[ "$rev" =~ ^[0-9a-f]{40}$ ]]
                override=(--image "nemochonk-sglang:${rev:0:10}")
                ;;
        esac
        cfg="$root/logs/eager-$job-$arm.yaml"
        docker run --rm -v "$repo/collector:/recipe:ro" -v "$cache:/cache:ro" \
            "$image" python3 /recipe/itt_eager_compare.py \
            "$arm" "/cache/$model/$snapshot/tekken.json" "${override[@]}" > "$cfg.tmp"
        mv "$cfg.tmp" "$cfg"
        printf 'ITT config: %s\n' "$cfg"
    done
    rocm-smi --showmeminfo vram --showpids
    exit
elif [[ "$mode" == compare ]]; then
    arms=("${@:2}")
    if [[ ${#arms[@]} == 0 ]]; then arms=(sglang vllm); fi
    cfgs=()
    for arm in "${arms[@]}"; do
        [[ "$arm" == sglang || "$arm" == vllm || "$arm" == sglang-fp8 || "$arm" == sglang-graph || "$arm" == sglang-mtp ]]
        cfg="eager-$job-$arm.yaml"
        [[ -s "$root/logs/$cfg" ]]
        cfgs+=("/app/repos/logs/$cfg")
    done
else
    [[ "$mode" == smoke ]]
fi

if [[ "$mode" == feature || "$mode" == eval ]]; then
    if [[ "$mode" == feature ]]; then gpus=(0 1 2 3); else gpus=(4 5 6 7); fi
    rocm-smi -d "${gpus[@]}" --showmeminfo vram | awk '
        { print }
        /VRAM Total Used Memory \(B\):/ { n++; if ($NF >= 1073741824) busy=1 }
        END { exit busy || n != 4 }
    '
else
    pids=$(rocm-smi --showpids)
    printf '%s\n' "$pids"
    [[ "$pids" == *"No KFD PIDs currently running"* ]]
fi
[[ -z "$(ss -H -ltn "sport = :$port")" ]]
docker inspect --format '{{.State.Running}}' "$ct" | awk '$0=="true"{yes=1} END{exit !yes}'

log="$root/logs/$mode-$job-$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash -c '
    export HOST_HF_HUB_CACHE=$1
    ct=$2
    shift 2
    for cfg; do
        docker exec -e HOST_HF_HUB_CACHE -e MLFLOW_ENABLE_DB_SDK=false "$ct" \
            inference-testing -c "$cfg"
        rc=$?
        printf "\nITT exit: %s\n" "$rc"
        [[ "$rc" == 0 ]] || exit "$rc"
    done
' _ "$cache" "$ct" "${cfgs[@]}" \
    > "$log" 2>&1 < /dev/null &
printf 'ITT PID: %s\nITT log: %s\n' "$!" "$log"
if [[ "$mode" == feature && "$arm" == chat ]]; then
    nohup docker run --rm --network host --entrypoint python3 \
        -v "$repo/collector:/recipe:ro" nemochonk-sglang:9092294fe2 \
        /recipe/check_streamed_tool.py > "${log%.log}-stream.log" 2>&1 < /dev/null &
    printf 'SSE log: %s\n' "${log%.log}-stream.log"
fi
