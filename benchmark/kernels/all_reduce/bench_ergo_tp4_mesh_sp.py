"""Benchmark the experimental Ergo TP4 BF16 sequence collectives on MI355X.

Run with:
    torchrun --standalone --nproc-per-node=4 bench_ergo_tp4_mesh_sp.py
"""

from __future__ import annotations

import argparse
import json
import os

import torch
import torch.distributed as dist
from sglang.kernels.ops.communication.ergo_tp4_mesh_sp import (
    ErgoTp4MeshSequenceCollective,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="2048,4096,8192,16384")
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--reuse-iterations", type=int, default=600)
    parser.add_argument("--workgroups", type=int, default=32)
    parser.add_argument("--required-speedup-pct", type=float, default=15.0)
    return parser.parse_args()


def timed_ms(fn, warmup: int, iterations: int, cpu_group):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier(group=cpu_group)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    local_ms = start.elapsed_time(end) / iterations
    values = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(values, local_ms, group=cpu_group)
    return max(values)


def relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    delta = (actual.float() - reference.float()).norm()
    scale = reference.float().norm().clamp_min(1e-12)
    return (delta / scale).item()


def check_correctness(
    mesh,
    rows: int,
    hidden_size: int,
    cpu_group,
    gpu_group,
    reuse_iterations: int,
):
    rank = dist.get_rank(cpu_group)
    torch.manual_seed(1000 + rank)
    full = torch.randn(rows, hidden_size, dtype=torch.bfloat16, device="cuda")
    shard_shape = (rows // 4, hidden_size)
    custom_shard = torch.empty(shard_shape, dtype=torch.bfloat16, device="cuda")
    custom_full = torch.empty_like(full)
    reference_shard_fp32 = torch.empty(shard_shape, dtype=torch.float32, device="cuda")
    dist.reduce_scatter_tensor(reference_shard_fp32, full.float(), group=gpu_group)
    reference_shard = reference_shard_fp32.bfloat16()
    reference_full = torch.empty_like(full)
    dist.all_gather_into_tensor(reference_full, reference_shard, group=gpu_group)

    mesh.reduce_scatter(full, custom_shard)
    mesh.all_gather(custom_shard, custom_full)
    torch.cuda.synchronize()
    rs_l2 = relative_l2(custom_shard, reference_shard)
    rs_max = (custom_shard.float() - reference_shard.float()).abs().max().item()
    ag_equal = torch.equal(custom_full, reference_full)

    for _ in range(reuse_iterations):
        mesh.reduce_scatter(full, custom_shard)
        mesh.all_gather(custom_shard, custom_full)
    torch.cuda.synchronize()
    reuse_equal = torch.equal(custom_full, reference_full)

    local = {
        "rs_relative_l2": rs_l2,
        "rs_max_abs": rs_max,
        "ag_bitwise_equal": ag_equal,
        "reuse_bitwise_equal": reuse_equal,
    }
    results = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(results, local, group=cpu_group)
    worst = {
        "rs_relative_l2": max(x["rs_relative_l2"] for x in results),
        "rs_max_abs": max(x["rs_max_abs"] for x in results),
        "ag_bitwise_equal": all(x["ag_bitwise_equal"] for x in results),
        "reuse_bitwise_equal": all(x["reuse_bitwise_equal"] for x in results),
    }
    worst["pass"] = (
        worst["rs_relative_l2"] <= 0.005
        and worst["ag_bitwise_equal"]
        and worst["reuse_bitwise_equal"]
    )
    return worst


def main():
    args = parse_args()
    rows_list = [int(value) for value in args.rows.split(",")]
    if any(rows <= 0 or rows % 4 for rows in rows_list):
        raise ValueError("each row count must be positive and divisible by four")

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    cpu_group = dist.group.WORLD
    if dist.get_world_size(cpu_group) != 4:
        raise ValueError("run this benchmark with four processes")
    gpu_group = dist.new_group(
        ranks=list(range(4)),
        backend="nccl",
        device_id=torch.device("cuda", local_rank),
    )

    hidden_size = args.hidden_size
    mesh = ErgoTp4MeshSequenceCollective(
        cpu_group,
        max(rows_list) * hidden_size,
        workgroups=args.workgroups,
    )
    correctness_rows = 8192 if 8192 in rows_list else rows_list[0]
    correctness = check_correctness(
        mesh,
        correctness_rows,
        hidden_size,
        cpu_group,
        gpu_group,
        args.reuse_iterations,
    )
    if dist.get_rank(cpu_group) == 0:
        print(
            json.dumps(
                {
                    "type": "correctness",
                    "rows": correctness_rows,
                    "workgroups": args.workgroups,
                    **correctness,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    if not correctness["pass"]:
        raise AssertionError(f"correctness failed: {correctness}")

    all_results = []
    for rows in rows_list:
        torch.manual_seed(2000 + dist.get_rank(cpu_group))
        full = torch.randn(rows, hidden_size, dtype=torch.bfloat16, device="cuda")
        local = torch.randn(
            rows // 4,
            hidden_size,
            dtype=torch.bfloat16,
            device="cuda",
        )
        rccl_shard = torch.empty_like(local)
        mesh_shard = torch.empty_like(local)
        rccl_full = torch.empty_like(full)
        mesh_full = torch.empty_like(full)

        def rccl_reduce_scatter(full=full, output=rccl_shard):
            return dist.reduce_scatter_tensor(output, full, group=gpu_group)

        def mesh_reduce_scatter(full=full, output=mesh_shard):
            return mesh.reduce_scatter(full, output)

        def rccl_all_gather(local=local, output=rccl_full):
            return dist.all_gather_into_tensor(output, local, group=gpu_group)

        def mesh_all_gather(local=local, output=mesh_full):
            return mesh.all_gather(local, output)

        def rccl_pair(full=full, shard=rccl_shard, gathered=rccl_full):
            dist.reduce_scatter_tensor(shard, full, group=gpu_group)
            return dist.all_gather_into_tensor(gathered, shard, group=gpu_group)

        def mesh_pair(full=full, shard=mesh_shard, gathered=mesh_full):
            mesh.reduce_scatter(full, shard)
            return mesh.all_gather(shard, gathered)

        operations = {
            "reduce_scatter": (rccl_reduce_scatter, mesh_reduce_scatter),
            "all_gather": (rccl_all_gather, mesh_all_gather),
            "pair": (rccl_pair, mesh_pair),
        }
        for operation, (rccl_fn, mesh_fn) in operations.items():
            rccl_ms = timed_ms(rccl_fn, args.warmup, args.iterations, cpu_group)
            mesh_ms = timed_ms(mesh_fn, args.warmup, args.iterations, cpu_group)
            result = {
                "type": "timing",
                "rows": rows,
                "hidden_size": hidden_size,
                "workgroups": args.workgroups,
                "operation": operation,
                "rccl_ms": rccl_ms,
                "mesh_ms": mesh_ms,
                "speedup_pct": (rccl_ms / mesh_ms - 1) * 100,
            }
            all_results.append(result)
            if dist.get_rank(cpu_group) == 0:
                print(json.dumps(result, sort_keys=True), flush=True)

    target = next(
        result
        for result in all_results
        if result["rows"] == correctness_rows and result["operation"] == "pair"
    )
    gate = {
        "type": "gate",
        "rows": correctness_rows,
        "workgroups": args.workgroups,
        "required_speedup_pct": args.required_speedup_pct,
        "measured_speedup_pct": target["speedup_pct"],
        "pass": target["speedup_pct"] >= args.required_speedup_pct,
    }
    if dist.get_rank(cpu_group) == 0:
        print(json.dumps(gate, sort_keys=True), flush=True)
        timings = {}
        for result in all_results:
            row = timings.setdefault(f"rows_{result['rows']}", {})
            row[result["operation"]] = {
                "rccl_ms": result["rccl_ms"],
                "mesh_ms": result["mesh_ms"],
                "speedup_pct": result["speedup_pct"],
            }
        print(
            "ITT_METRICS_JSON:"
            + json.dumps(
                {
                    "correctness": correctness,
                    "timings": timings,
                    "gate": gate,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    mesh.close()
    dist.barrier(group=cpu_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
