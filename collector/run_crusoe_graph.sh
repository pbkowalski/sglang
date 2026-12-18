#!/usr/bin/env bash
set -euo pipefail

dir=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
exec bash "$dir/run_crusoe_smoke.sh" compare sglang-graph
