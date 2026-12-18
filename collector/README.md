# NemoChonk Flash on MI355X

The first gate serves the official Flash checkpoint on four MI355X GPUs.
The gate uses eager execution, BF16 attention K/V and FP8 index keys.
The gate does not use MTP.

## Published image

Use `amdsiloai/sglang-private:collector_261218_nemochonk_mi355x@sha256:1ac328c44c6250262172a7ad60b5f0c003991d72728577c8ca728fa5fd7e3b4e`.
The image uses SGLang source revision `9092294fe27fe06231465ab7ad2eb2359f1d8516`.
The image uses Torch `2.11.0+rocm10.0.0`, Triton `3.9.0+gitb7ddcf86`, and Transformers `5.19.0`.
The Dockerfile gives the AITER commit and the `mistral-common` version.
The installed SGLang package metadata identifies the base image. The source checkout takes precedence at runtime.

The [FP8 decode graph run](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/8576b051fc064e16aaf7aa23246f0f95) has the tested config and the component test log.
The graph run matches the [FP8 eager run](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/92ede2e7605647ffbaefab74c4b3cbd3) for all 16 output tokens and their log probabilities.
The image does not contain the MTP port.

The [experimental MTP run](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/3983878689942479/runs/59c2707366b34f7eafca3cb51060640a) uses `e700b25809`.
It uses FP8 target K/V and BF16 draft K/V. Both output token sequences match FP8 eager.
The server log shows zero, partial, and full draft acceptance. This check does not establish accuracy.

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
