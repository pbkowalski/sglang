# NemoChonk Flash on MI355X

The first gate serves the official Flash checkpoint on four MI355X GPUs.
The gate uses eager execution, BF16 attention K/V and FP8 index keys.
The gate does not use MTP.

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
2. Set `SGLANG_REV` to the full commit SHA.
3. Build the image from the `collector` directory.
4. Run the gfx950 component tests on the image.
5. Run [itt_smoke.yaml](itt_smoke.yaml) with ITT after the component tests pass.

```bash
docker build --build-arg SGLANG_REV="$(git rev-parse HEAD)" \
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
