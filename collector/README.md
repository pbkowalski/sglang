# NemoChonk Flash on MI355X

## What we changed

[sglang#59290](https://github.com/sgl-project/sglang/pull/59290) adds the NemoChonk model to SGLang. It uses NVIDIA kernels.
The MI355X port keeps the model, checkpoint loading, and cache ownership from that PR.
It adds ROCm implementations for three parts of the forward pass.
[vllm#75400](https://github.com/vllm-project/vllm/pull/75400) provides the MI355X reference. The SGLang image does not run vLLM.

| What the NVIDIA path uses | What the MI355X port adds |
| --- | --- |
| FlashInfer GDP for recurrent layers | [Triton recurrence](https://github.com/pbkowalski/sglang/commit/93dead9e65) for prefill and decode. It keeps FP32 state in SGLang's cache slots and applies all three Householder updates per token. |
| DeepGEMM scoring and FlashInfer top-k for sparse attention | [AITER scoring and SGLang top-k slot mapping](https://github.com/pbkowalski/sglang/commit/8a0eab290c). The port reuses Triton attention over the selected K/V rows. |
| CuTe-DSL for packed MXFP4 experts | [A gfx950 Triton expert kernel](https://github.com/pbkowalski/sglang/commit/e749687cdd) that reads the packed checkpoint weights and uses MXFP8 activations. SGLang still handles expert routing and TP reduction. |

The [ROCm launch changes](https://github.com/pbkowalski/sglang/commit/dee1dc75af) select Triton experts and BF16 K/V by default.
The [quantization gate change](https://github.com/pbkowalski/sglang/commit/74e01f888f) lets gfx950 load the packed checkpoint.
The [processor fallback](https://github.com/pbkowalski/sglang/commit/9c67021fc2) builds the Pixtral processor from the checkpoint config and Tekken tokenizer.
The checkpoint has no Hugging Face processor files.

The port first serves the checkpoint on four MI355X GPUs with BF16 attention K/V and FP8 index keys.
The published image also adds [packed FP8 attention K/V](https://github.com/pbkowalski/sglang/commit/e015d9c4d7) and [decode graph replay](https://github.com/pbkowalski/sglang/commit/ba3d6e2aa0).
Neither feature is necessary for BF16 eager serving. The published image does not have the experimental MTP port.

[Compare the imported SGLang PR with the published image source](https://github.com/pbkowalski/sglang/compare/30767c7400827cd1aaedd259ab1d7412270cb4c9...9092294fe27fe06231465ab7ad2eb2359f1d8516).

## Published image

Use `amdsiloai/sglang-private:collector_261218_nemochonk_mi355x@sha256:1ac328c44c6250262172a7ad60b5f0c003991d72728577c8ca728fa5fd7e3b4e`.
The image uses SGLang source revision `9092294fe27fe06231465ab7ad2eb2359f1d8516`.
The image uses Torch `2.11.0+rocm10.0.0`, Triton `3.9.0+gitb7ddcf86`, and Transformers `5.19.0`.
The Dockerfile gives the AITER commit and the `mistral-common` version.
The installed SGLang package metadata identifies the base image. The source checkout takes precedence at runtime.

The [FP8 decode graph run](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/8576b051fc064e16aaf7aa23246f0f95) has the tested config and the component test log.
The graph run matches the [FP8 eager run](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/92ede2e7605647ffbaefab74c4b3cbd3) for all 16 output tokens and their log probabilities.

The [chat check](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/c330d67cd2b046efae2b1a0bfb51ec3b) verifies a Pixtral image, a separate reasoning response, and a streamed tool call.
The [250K retrieval check](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/c12b64794c1745dbb0df64b4f3829a72) returns the expected code on both requests.
The second request reuses 249,984 prefix tokens.
At 499,996 tokens, [FP8 K/V](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/7b6bad62b58b4cc185d287e921cf83b0) emits EOS without an answer.
[BF16 K/V](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/ff026f12bb894786bbe1f0def5125367) returns the code on the same prompt and image.
The [900K BF16 raw request](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/9bb23f80fc444d8bb7223e69bbccf2ea) processes 899,992 tokens and emits EOS without an answer.
The [900K BF16 chat request](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/5f8c692098d541f5ad1bcf58f9493ca8) returns the code at 900,004 tokens. Use native chat for this workload.

The [experimental MTP run](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/59c2707366b34f7eafca3cb51060640a) uses `e700b25809`.
It uses FP8 target K/V and BF16 draft K/V. Both output token sequences match FP8 eager.
The server log shows zero, partial, and full draft acceptance. This check does not establish accuracy.
Set `SGLANG_REV=e700b258097dcde772eb95501811c33c2370f7e1` to build the experimental image. Keep the published image tag unchanged.

| Input | Pin |
| --- | --- |
| SGLang base | `99092dd9cb88c3b6bb8dc288ea2e31ce6e0ee6d3` |
| Model integration | [sglang#59290](https://github.com/sgl-project/sglang/pull/59290) at `0c7e1e3ebcbe825c109e5c780f168993ba15d3a9` |
| gfx950 reference | [vllm#75400](https://github.com/vllm-project/vllm/pull/75400) at `3d4a881807c1b9823d5b8a194482c058f55037b4` |
| Checkpoint | [NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/bc99044e7a0f40f04f349437a65aa4d4677124fc) at `bc99044e7a0f40f04f349437a65aa4d4677124fc` |
| ITT | `b4cc32fd9369fb791e90621e4de65130e9b50caa` |
| ROCm and kernel packages | Base image and versions in [Dockerfile](Dockerfile) |

## Build and check

1. Push the collector commit to the `pbkowalski/sglang` fork.
2. Set `SGLANG_REV` to the full commit SHA of the source to build.
3. Build the image from the `collector` directory.
4. Run the gfx950 component tests on the image.
5. Run [itt_smoke.yaml](itt_smoke.yaml) with ITT after the component tests pass.

```bash
docker build --build-arg SGLANG_REV=9092294fe27fe06231465ab7ad2eb2359f1d8516 \
  -t amdsiloai/sglang-private:collector_261218_nemochonk_mi355x collector
```

Set `HOST_HF_HUB_CACHE` to the cache that has the pinned checkpoint.
The smoke config uses the Databricks experiment `/mistralai--NemoChonk-Flash-422B-A24B-Preview_sgl`.
Check the run status, request results and Docker server log in MLflow.
Record the tested image digest and the MLflow run links after the test.

## Compare eager text

1. Build the vLLM reference image on the same node.
2. Generate each ITT config with the `tekken.json` file from the pinned checkpoint.
3. Run each config with ITT on the same four MI355X GPUs.
4. Check the experiment for both runs.
5. Check `config.yaml`, `commands.txt`, the server log and `benchmark_results/` in both runs.
6. Compare the output text, the prompt token counts and the token log probabilities.

```bash
docker build --network=host -f collector/vllm.Dockerfile \
  -t nemochonk-vllm-ref:3d4a8818 collector
python3 collector/itt_eager_compare.py sglang /path/to/tekken.json > itt_eager_sglang.yaml
python3 collector/itt_eager_compare.py vllm /path/to/tekken.json > itt_eager_vllm.yaml
```

Both configs use the same Databricks experiment as the smoke config.
Both configs use BF16 attention K/V and disable graphs and MTP.
The measured request batches one short prompt with one prompt over 2,048 tokens.

## Check chat and long context

1. Pull the published image by digest.
2. Verify that the local ITT tag has the same image ID as the digest.
3. Generate an ITT config with [itt_feature_checks.py](itt_feature_checks.py).
4. Select `chat`, `250k`, `500k-bf16`, `900k-bf16`, or `900k-bf16-chat`.
5. Run the config with ITT. Check the request results and Docker server log in MLflow.

The chat config uses the `mistral` reasoning and tool parsers.
Run [check_streamed_tool.py](check_streamed_tool.py) while the chat server runs.
The `250k` config uses FP8 K/V. Use BF16 K/V for the longer retrieval checks.
Each retrieval config checks one synthetic code in the middle of the prompt.

## Check GSM8K accuracy

| Arm | Correct | Flexible-extract |
| --- | ---: | ---: |
| [SGLang](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/1dc73921f25946e588c7aeb17c60be80) | 1,114 / 1,319 | 84.46% |
| [vLLM](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/d30ef408d6c1456cabeeb5ddb29e7faf) | 1,103 / 1,319 | 83.62% |

Both runs use the same four MI355X GPUs, BF16 K/V, eager execution, and no MTP.
Both runs use zero-shot chat, 16,384 maximum generation tokens, and high reasoning.
Both runs use temperature 1.0, top_p 1.0, min_p 0.005, and no `Question:` stop.
Each arm has one run. The same extractor rejects some correct numeric answers in each arm.
The results do not give an accuracy score for FP8 K/V, decode graphs, or MTP.

Use `--gsm8k` with [itt_eager_compare.py](itt_eager_compare.py) to generate each config.
Run both configs with ITT. Check the scores and the per-question results in the Databricks experiment.
