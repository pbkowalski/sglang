"""Write an ITT config for one arm of the eager text comparison."""

import argparse
from pathlib import Path

import yaml
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arm", choices=("sglang", "vllm", "sglang-fp8", "sglang-graph", "sglang-mtp")
    )
    parser.add_argument("tekken", type=Path)
    parser.add_argument("--image")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    config = yaml.safe_load((root / "itt_smoke.yaml").read_text())
    reporting = config["reporting"]
    reporting["args"]["run_name"] = f"nemochonk-flash-gfx950-tp4-eager-{args.arm}"
    server = config["server"]["args"]
    flags = server["args"]
    model, revision, port = (flags[key] for key in ("model", "revision", "port"))
    if args.arm in ("sglang-fp8", "sglang-graph", "sglang-mtp"):
        flags["kv-cache-dtype"] = "fp8_e4m3"
        if args.arm == "sglang-graph":
            reporting["args"]["run_name"] = (
                "nemochonk-flash-gfx950-tp4-fp8-decode-graph"
            )
            del flags["disable-decode-cuda-graph"]
            flags.update(
                {
                    "cuda-graph-max-bs-decode": flags["max-running-requests"],
                    "decode-log-interval": 1,
                }
            )
        elif args.arm == "sglang-mtp":
            flags.update(
                {
                    "speculative-algorithm": "EAGLE",
                    "speculative-draft-model-revision": revision,
                    "speculative-num-steps": 3,
                    "speculative-eagle-topk": 1,
                    "speculative-num-draft-tokens": 4,
                    "speculative-draft-kv-cache-dtype": "bfloat16",
                    "decode-log-interval": 1,
                }
            )
    elif args.arm == "vllm":
        reporting["args"].pop("tags")
        server.update(
            image="nemochonk-vllm-ref:3d4a8818",
            command=f"vllm.entrypoints.cli.main serve {model}",
            args={
                "revision": revision,
                "tokenizer-revision": revision,
                "tokenizer-mode": "mistral",
                "config-format": "mistral",
                "load-format": "mistral",
                "safetensors-load-strategy": "eager",
                "host": flags["host"],
                "port": port,
                "tensor-parallel-size": flags["tensor-parallel-size"],
                "seed": flags["random-seed"],
                "max-model-len": flags["context-length"],
                "max-num-seqs": flags["max-running-requests"],
                "max-num-batched-tokens": flags["chunked-prefill-size"],
                "enable-chunked-prefill": True,
                "kv-cache-dtype": "bfloat16",
                "enforce-eager": True,
            },
            environment={"HF_HUB_OFFLINE": "1", "VLLM_ROCM_USE_AITER": "1"},
        )
    if args.image:
        server["image"] = args.image

    tokenizer = MistralTokenizer.from_file(
        str(args.tekken)
    ).instruct_tokenizer.tokenizer
    short = "Two plus two equals"
    long = (
        "The secret word is Helsinki.\n"
        + " 0 1 2 3 4 5 6 7 8 9\n" * 220
        + "The secret word is"
    )
    assert (
        2048
        < len(tokenizer.encode(long, bos=True, eos=False))
        < flags["context-length"] - 8
    )
    warmup, measured = config["benchmarks"]
    for bench, prompt in ((warmup, short), (measured, [short, long])):
        bench["args"].update(
            url=f"http://127.0.0.1:{port}/v1/completions",
            json={
                "model": model,
                "prompt": prompt,
                "temperature": 0,
                "seed": flags["random-seed"],
                "max_tokens": 8,
                "logprobs": 5,
            },
        )
    print(yaml.safe_dump(config, sort_keys=False), end="")


if __name__ == "__main__":
    main()
