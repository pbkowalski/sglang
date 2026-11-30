import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path


UNTUNED_FIELDS = (
    "token",
    "model_dim",
    "inter_dim",
    "expert",
    "topk",
    "act_type",
    "dtype",
    "q_dtype_a",
    "q_dtype_w",
    "q_type",
    "use_g1u1",
    "doweight_stage1",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--err-ratio", type=float, required=True)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tuned_path = args.output.with_suffix(".csv")
    log_path = args.output.with_suffix(".log")
    with tempfile.TemporaryDirectory(prefix="pr41573-tune-") as directory:
        untuned_path = Path(directory) / "untuned.csv"
        with untuned_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=UNTUNED_FIELDS)
            writer.writeheader()
            writer.writerow(
                {
                    "token": args.rows,
                    "model_dim": 6144,
                    "inter_dim": 2048,
                    "expert": 48,
                    "topk": 8,
                    "act_type": "ActivationType.Silu",
                    "dtype": "torch.bfloat16",
                    "q_dtype_a": "torch.float4_e2m1fn_x2",
                    "q_dtype_w": "torch.float4_e2m1fn_x2",
                    "q_type": "QuantType.per_1x32",
                    "use_g1u1": 1,
                    "doweight_stage1": 0,
                }
            )

        command = [
            "python",
            "/sgl-workspace/aiter/csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py",
            "-i",
            str(untuned_path),
            "-o",
            str(tuned_path),
            "--errRatio",
            str(args.err_ratio),
            "--batch",
            "1",
            "--mp",
            "1",
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iterations),
            "--timeout",
            "900",
            "--all",
        ]
        completed = subprocess.run(
            command,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        log_path.write_text(completed.stdout)

    tuned_rows = []
    if tuned_path.exists():
        with tuned_path.open() as handle:
            tuned_rows = list(csv.DictReader(handle))
    result = {
        "exit_code": completed.returncode,
        "err_ratio": args.err_ratio,
        "rows": args.rows,
        "tuned_row_count": len(tuned_rows),
        "tuned_rows": tuned_rows,
        "log_path": str(log_path),
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))
    if completed.returncode:
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
