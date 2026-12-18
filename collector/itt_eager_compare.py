"""Write an ITT config for one arm of the eager text comparison."""

import argparse
import json
from pathlib import Path

import yaml
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


def use_vllm_reference(server):
    flags = server["args"]
    model, revision = flags["model"], flags["revision"]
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
            "port": flags["port"],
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arm", choices=("sglang", "vllm", "sglang-fp8", "sglang-graph", "sglang-mtp")
    )
    parser.add_argument("tekken", type=Path)
    parser.add_argument("--image")
    parser.add_argument("--gsm8k", action="store_true")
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
        use_vllm_reference(server)
    if args.image:
        server["image"] = args.image
    if args.gsm8k:
        if args.arm not in ("sglang", "vllm"):
            parser.error("--gsm8k requires the SGLang or vLLM BF16 arm")
        flags = server["args"]
        flags["reasoning-parser"] = "mistral"
        flags["port"] = 18081
        server["environment"]["ROCR_VISIBLE_DEVICES"] = "4,5,6,7"
        context, concurrent = 18_432, 16
        if args.arm == "sglang":
            flags.update(
                {
                    "context-length": context,
                    "max-running-requests": concurrent,
                    "max-total-tokens": 131_072,
                }
            )
        else:
            flags.update({"max-model-len": context, "max-num-seqs": concurrent})
        reporting["args"].pop("tags", None)
        reporting["args"]["run_name"] = f"nemochonk-flash-gfx950-tp4-gsm8k-{args.arm}"
        endpoint = f"http://127.0.0.1:{flags['port']}"
        url = endpoint + "/v1/chat/completions"
        warmup = config["benchmarks"][0]
        warmup["ready_check"]["url"] = endpoint + "/health"
        warmup["args"].update(
            url=url,
            json={
                "model": model,
                "messages": [{"role": "user", "content": "What is 4 + 5?"}],
                "max_tokens": 64,
                "seed": 42,
                "reasoning_effort": "high",
                "temperature": 1.0,
                "top_p": 1.0,
                "min_p": 0.005,
            },
        )
        config["benchmarks"] = [
            warmup,
            {
                "type": "lm_eval",
                "args": {
                    "model": "local-chat-completions",
                    "model_args": (
                        f"model={model},base_url={url},num_concurrent={concurrent},"
                        "tokenized_requests=False,timeout=3600,max_retries=1"
                    ),
                    "tasks": "gsm8k",
                    "num_fewshot": 0,
                    "apply_chat_template": True,
                    "gen_kwargs": json.dumps(
                        {
                            "temperature": 1.0,
                            "top_p": 1.0,
                            "min_p": 0.005,
                            "reasoning_effort": "high",
                            "max_gen_toks": 16_384,
                            "until": [],
                            "do_sample": True,
                        },
                        separators=(",", ":"),
                    ),
                    "batch_size": concurrent,
                    "log_samples": True,
                    "seed": 42,
                },
            },
        ]
        print(yaml.safe_dump(config, sort_keys=False), end="")
        return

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
