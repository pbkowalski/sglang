import argparse
import json
from pathlib import Path

import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_moe
from aiter.ops.flydsl.moe_common import GateMode


def metrics(reference, candidate):
    ref = reference.float()
    out = candidate.float()
    diff = (out - ref).abs()
    ref_norm = torch.linalg.vector_norm(ref).clamp_min(1e-30)
    out_norm = torch.linalg.vector_norm(out).clamp_min(1e-30)
    return {
        "relative_l2": float((torch.linalg.vector_norm(out - ref) / ref_norm).item()),
        "cosine": float((torch.sum(ref * out) / (ref_norm * out_norm)).item()),
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.mean().item()),
        "p99_abs": float(torch.quantile(diff.flatten(), 0.99).item()),
        "finite": bool(torch.isfinite(out).all().item()),
    }


def load_capture(root, rank, layer, rows, device):
    weights = torch.load(
        root / f"weights_rank{rank}_layer{layer}.pt",
        map_location="cpu",
        weights_only=False,
    )
    calls = sorted(root.glob(f"call_rank{rank}_layer{layer}_m{rows}_*.pt"))
    if not calls:
        raise FileNotFoundError(f"no call capture under {root} for M={rows}")
    call = torch.load(calls[0], map_location="cpu", weights_only=False)
    for key, value in list(weights.items()):
        if isinstance(value, torch.Tensor):
            weights[key] = value.to(device)
    for key, value in list(call.items()):
        if isinstance(value, torch.Tensor):
            call[key] = value.to(device)
    weights["w13_weight"].is_shuffled = True
    weights["w2_weight"].is_shuffled = True
    return weights, call


def run_moe(weights, call, gate_mode, quant_dtype_a=None):
    kwargs = {
        "hidden_states": call["hidden_states"],
        "w1": weights["w13_weight"],
        "w2": weights["w2_weight"],
        "topk_weight": call["topk_weights"],
        "topk_ids": call["topk_ids"],
        "activation": ActivationType.Silu,
        "quant_type": QuantType.per_1x32,
        "w1_scale": weights["w13_scale"],
        "w2_scale": weights["w2_scale"],
        "expert_mask": weights["expert_mask"],
        "doweight_stage1": weights["doweight_stage1"],
        "hidden_pad": weights["hidden_pad"],
        "intermediate_pad": weights["intermediate_pad"],
        "gate_mode": gate_mode,
    }
    if quant_dtype_a is not None:
        kwargs["quant_dtype_a"] = quant_dtype_a
    return fused_moe(**kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a4-root", type=Path, required=True)
    parser.add_argument("--a8-root", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--layer", type=int, default=35)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    device = torch.device("cuda")
    a4_weights, a4_call = load_capture(
        args.a4_root, args.rank, args.layer, args.rows, device
    )
    a8_weights, a8_call = load_capture(
        args.a8_root, args.rank, args.layer, args.rows, device
    )

    variants = {
        "a4_separated": lambda: run_moe(a4_weights, a4_call, GateMode.SEPARATED.value),
        "a8_interleaved": lambda: run_moe(
            a8_weights,
            a4_call,
            GateMode.INTERLEAVE.value,
            quant_dtype_a=dtypes.fp8,
        ),
        "a8_interleaved_native_input": lambda: run_moe(
            a8_weights,
            a8_call,
            GateMode.INTERLEAVE.value,
            quant_dtype_a=dtypes.fp8,
        ),
        "a16_interleaved": lambda: run_moe(
            a8_weights,
            a4_call,
            GateMode.INTERLEAVE.value,
            quant_dtype_a=dtypes.bf16,
        ),
        "a16_separated": lambda: run_moe(
            a4_weights,
            a4_call,
            GateMode.SEPARATED.value,
            quant_dtype_a=dtypes.bf16,
        ),
        "a8_separated": lambda: run_moe(
            a4_weights,
            a4_call,
            GateMode.SEPARATED.value,
            quant_dtype_a=dtypes.fp8,
        ),
    }

    outputs = {}
    errors = {}
    with torch.inference_mode():
        for name, fn in variants.items():
            try:
                outputs[name] = fn()
            except Exception as error:
                errors[name] = f"{type(error).__name__}: {error}"

    comparisons = {}
    captured_a4 = a4_call["output"]
    captured_a8 = a8_call["output"]
    if "a4_separated" in outputs:
        comparisons["captured_a4__vs__a4_separated"] = metrics(
            captured_a4, outputs["a4_separated"]
        )
    if "a8_interleaved_native_input" in outputs:
        comparisons["captured_a8__vs__a8_interleaved_native_input"] = metrics(
            captured_a8, outputs["a8_interleaved_native_input"]
        )
    for left, right in (
        ("a4_separated", "a8_interleaved"),
        ("a4_separated", "a16_separated"),
        ("a8_interleaved", "a16_interleaved"),
        ("a8_separated", "a8_interleaved"),
    ):
        if left in outputs and right in outputs:
            comparisons[f"{left}__vs__{right}"] = metrics(outputs[left], outputs[right])

    result = {
        "rank": args.rank,
        "layer": args.layer,
        "rows": args.rows,
        "a4_capture": {
            key: a4_call.get(key)
            for key in ("path", "gate_mode", "fp8_activations", "quant_type")
        },
        "a8_capture": {
            key: a8_call.get(key)
            for key in ("path", "gate_mode", "fp8_activations", "quant_type")
        },
        "comparisons": comparisons,
        "errors": errors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
