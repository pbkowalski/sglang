# collector_261209_amazon_ergo_global_splits

This image tunes the Amazon Ergo persistent global-attention split count.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261209_amazon_ergo_global_splits@sha256:024b22c49e7654cf87315b2739939d9683ffc4a1850b8c16c6f90b7ee37d1589` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | Split 64 passes; split 32 faults; split 64 is neutral |

## Versions

| Part | Version | Source |
| --- | --- | --- |
| SGLang | `86c1f75a2c5622731712caa0a8cc63d54cf0678d` | this branch |
| SGLang base | `6c383e7e85130cc1702a2050bd26aa87f5926f59` | base image |
| AITER | `09497204a230a265b419f27965563ed5325c9562` | base image |
| Triton | `b7ddcf86c095de79527ba3098503e73158bb94bd` | base image |
| sgl-amd-mono | `28a4c4d95839a2741a9ed8b5f3e4e199dc1cb931` | Pawel tuning branch |
| torch | 2.11.0 | base image |
| ROCm | 10.0 | base image |

## Open changes

| Project | Change | Pin |
| --- | --- | --- |
| SGLang | [sglang#56107](https://github.com/sgl-project/sglang/pull/56107), runtime stack | `86c1f75a2c5622731712caa0a8cc63d54cf0678d` |
| SGLang | [sglang#56106](https://github.com/sgl-project/sglang/pull/56106), model fast paths | included in the stack |
| SGLang | [sglang#56093](https://github.com/sgl-project/sglang/pull/56093), MI355X MoE kernels | included in the stack |
| SGLang | [sglang#56092](https://github.com/sgl-project/sglang/pull/56092), boundary and attention kernels | included in the stack |
| sgl-amd-mono | [sgl-amd-mono#291](https://github.com/sgl-project/sgl-amd-mono/pull/291), low-batch launches | `7a6dc1e774a95986c77e674862b1893ce0c05267` |
| sgl-amd-mono | Global-attention split override | `28a4c4d95839a2741a9ed8b5f3e4e199dc1cb931` |

The collector uses the full head of [sglang#56107](https://github.com/sgl-project/sglang/pull/56107).
That head contains its open dependency stack.

## Server

- Model: `Amazon-FMR/Ergo`.
- Hardware: MI355X.
- The initial comparison uses lossless MXFP4 experts.
- The first test does not enable DSpark or lossy W4A8 prefill.
- Use `--moe-runner-backend triton` to select the new MI355X MoE path.
- Set `SGLANG_ERGO_GLOBAL_ATTN_SPLITS=64` for the 8k prefix regime.
- The default value `128` preserves [sgl-amd-mono#291](https://github.com/sgl-project/sgl-amd-mono/pull/291).
- MLflow: [split-64 A/B](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/201745293331688/runs/866cad27bbc341a6b6a6cd8166c4160e).

## Warnings

- The stack targets TP4 and EP4.
- The stack is a draft and has several open dependencies.
- Recheck the official checkpoint revision before each run.
- Split 64 changes throughput by −0.24%.
- Split 32 causes a multi-GPU memory fault. Do not use it.
