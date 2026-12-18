"""Write an ITT config for one long-context or chat feature check."""

import argparse
import base64
import io
from pathlib import Path

import yaml
from itt_eager_compare import use_vllm_reference


def long_prompt(tokenizer, budget):
    filler = "Each small archive keeps a plain record of its weekly inventory.\n"
    needle = "\nThe cobalt vault code is AMBER-9417.\n"
    question = "\nGive the cobalt vault code. Respond with the code only.\nCode:"

    def make_prompt(lines):
        return filler * (lines // 2) + needle + filler * (lines - lines // 2) + question

    def count(text):
        return len(tokenizer.encode(text, bos=True, eos=False))

    lines = budget * 128 // (count(filler * 128) - 1)
    prompt = make_prompt(lines)
    while (tokens := count(prompt)) > budget:
        lines -= max(1, (tokens - budget) * lines // tokens)
        prompt = make_prompt(lines)
    assert budget - 64 <= tokens <= budget, (tokens, budget)
    return prompt


def chat_requests(model):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (192, 192), "red").save(buffer, format="PNG")
    image = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    def chat(content, **kwargs):
        return dict(
            model=model,
            messages=[{"role": "user", "content": content}],
            temperature=0,
            seed=42,
            max_tokens=1024,
            reasoning_effort="low",
            **kwargs,
        )

    vision = chat(
        [
            {
                "type": "text",
                "text": "Name the color in this image. Answer in one word.",
            },
            {"type": "image_url", "image_url": {"url": image}},
        ]
    )
    reasoning = chat("A box has 12 red balls and 8 blue balls. What fraction is red?")
    reasoning["reasoning_effort"] = "high"
    tool = chat(
        "Use the get_weather tool to look up the weather in Helsinki.",
        tool_choice="auto",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
    )
    return vision, reasoning, tool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arm",
        choices=(
            "250k",
            "500k",
            "500k-bf16",
            "500k-vllm",
            "500k-chat",
            "900k",
            "900k-bf16",
            "900k-chat",
            "chat",
        ),
    )
    parser.add_argument("tekken", type=Path)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    config = yaml.safe_load(Path(__file__).with_name("itt_smoke.yaml").read_text())
    reporting = config["reporting"]["args"]
    reporting.pop("tags", None)
    bf16 = args.arm.endswith("-bf16")
    stage = f"bf16-{args.arm.removesuffix('-bf16')}" if bf16 else f"fp8-{args.arm}"
    if args.arm == "500k-vllm":
        stage = "vllm-bf16-500k"
    reporting["run_name"] = f"nemochonk-flash-gfx950-tp4-{stage}"
    server = config["server"]["args"]
    server["image"] = args.image
    flags = server["args"]
    flags["kv-cache-dtype"] = "bfloat16" if bf16 else "fp8_e4m3"
    warmup = config["benchmarks"][0]
    endpoint = f"http://127.0.0.1:{flags['port']}"

    def request(path, payload, timeout=600):
        return {
            "type": "request",
            "args": {"url": endpoint + path, "timeout": timeout, "json": payload},
        }

    warmup["args"]["json"]["rid"] = f"{args.arm}-warmup"
    warmup["args"]["json"]["sampling_params"]["sampling_seed"] = flags["random-seed"]
    if args.arm == "chat":
        flags.update({"reasoning-parser": "mistral", "tool-call-parser": "mistral"})
        measured = [
            request("/v1/chat/completions", payload)
            for payload in chat_requests(flags["model"])
        ]
    else:
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        budget = int(args.arm.split("-")[0].removesuffix("k")) * 1000
        flags.update(
            {
                "context-length": budget + 2048,
                "max-total-tokens": budget + 4096,
                "max-running-requests": 1,
            }
        )
        tokenizer = MistralTokenizer.from_file(
            str(args.tekken)
        ).instruct_tokenizer.tokenizer
        text = long_prompt(tokenizer, budget)
        if args.arm.endswith("-chat"):
            flags["reasoning-parser"] = "mistral"
            measured = [
                request(
                    "/v1/chat/completions",
                    {
                        "model": flags["model"],
                        "messages": [
                            {"role": "user", "content": text.removesuffix("\nCode:")}
                        ],
                        "reasoning_effort": "low",
                        "temperature": 0,
                        "max_tokens": 128,
                        "seed": flags["random-seed"],
                    },
                    timeout=7200,
                )
            ]
        elif args.arm == "500k-vllm":
            use_vllm_reference(server)
            warmup["args"].update(
                url=endpoint + "/v1/completions",
                json={
                    "model": flags["model"],
                    "prompt": "The capital of Finland is",
                    "temperature": 0,
                    "max_tokens": 8,
                    "seed": flags["random-seed"],
                },
            )
            measured = [
                request(
                    "/v1/completions",
                    {
                        "model": flags["model"],
                        "prompt": text,
                        "add_special_tokens": True,
                        "temperature": 0,
                        "max_tokens": 16,
                        "seed": flags["random-seed"],
                        "logprobs": 5,
                    },
                    timeout=7200,
                ),
            ]
        else:
            payload = {
                "text": text,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 16,
                    "sampling_seed": flags["random-seed"],
                },
                "rid": f"retrieval-{args.arm}",
                "return_logprob": True,
                "logprob_start_len": -1,
            }
            measured = [request("/generate", payload, timeout=7200)]
            if args.arm == "250k":
                # Keep the long prefix. Change the question to test the cached path.
                second = {**payload, "rid": "retrieval-250k-reuse"}
                second["text"] = payload["text"].replace(
                    "Give the cobalt vault code.", "Copy the code for the cobalt vault."
                )
                measured.append(request("/generate", second, timeout=7200))
    config["benchmarks"] = [warmup, *measured]
    print(yaml.safe_dump(config, sort_keys=False), end="")


if __name__ == "__main__":
    main()
