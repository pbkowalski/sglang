#!/usr/bin/env bash
set -euo pipefail

image=amdsiloai/sglang-private:collector_261218_nemochonk_mi355x
for id in $(docker ps --filter "ancestor=$image" --format '{{.ID}}'); do
    docker inspect --format '{{.Name}} {{.State.Status}} {{.State.StartedAt}}' "$id"
    docker top "$id" -o pid,stat,wchan:32,time,rss,comm
done
rocm-smi --showmeminfo vram --showuse

shopt -s nullglob
for dir in /mnt/m2m_nobackup/"$USER"/nemochonk-hf/hub/models--mistralai--NemoChonk-Flash-422B-A24B-Preview*; do
    du -sb "$dir"
done
