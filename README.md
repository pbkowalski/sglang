# collector_261208_amazon_ergo_expert_grid

This image tunes the Amazon Ergo MI355X decode expert workgroup count.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261208_amazon_ergo_expert_grid@sha256:583f8e58d46b37d4ea7e029cfb592bff523d4044e56db91b7dbd94e323a21cf7` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | 21 GPU tests pass; the performance A/B is neutral |

## Versions

| Part | Version | Source |
| --- | --- | --- |
| SGLang | `b2c21e41547fae08d5ec41d06eaecd4907e72148` | this branch |
| SGLang base | `6c383e7e85130cc1702a2050bd26aa87f5926f59` | base image |
| AITER | `09497204a230a265b419f27965563ed5325c9562` | base image |
| Triton | `b7ddcf86c095de79527ba3098503e73158bb94bd` | base image |
| sgl-amd-mono | `7a6dc1e774a95986c77e674862b1893ce0c05267` | open PR head |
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
| SGLang | Decode expert grid override | `b2c21e41547fae08d5ec41d06eaecd4907e72148` |

The collector uses the full head of [sglang#56107](https://github.com/sgl-project/sglang/pull/56107).
That head contains its open dependency stack.

## Server

- Model: `Amazon-FMR/Ergo`.
- Hardware: MI355X.
- The initial comparison uses lossless MXFP4 experts.
- The first test does not enable DSpark or lossy W4A8 prefill.
- Use `--moe-runner-backend triton` to select the new MI355X MoE path.
- Set `SGLANG_ERGO_EXPERT_WG_PER_CU=2` to test two workgroups per CU.
- The default value `1` preserves the upstream stack.
- MLflow: [C32 A/B](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/201745293331688/runs/026e55729dd149e2a66cc2fe585351b4).

## Warnings

- The stack targets TP4 and EP4.
- The stack is a draft and has several open dependencies.
- Recheck the official checkpoint revision before each run.
- Throughput changes by −0.45% at 1k and −0.13% at 8k.
