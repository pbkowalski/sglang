# collector_261208_amazon_ergo_expert_layout

This image tests alternate Amazon Ergo MI355X decode expert layouts.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261208_amazon_ergo_expert_layout@sha256:e48387eb404f4aed1d032b121a9d02cdbe868215ae1373f8d01bbda0dfa9ba80` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | Both layouts pass 24 GPU tests; both performance tests regress |

## Versions

| Part | Version | Source |
| --- | --- | --- |
| SGLang | `99d5c6eba2a8c1b40e8b85a47b40766ed0448db7` | this branch |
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
| SGLang | Decode expert layout overrides | `99d5c6eba2a8c1b40e8b85a47b40766ed0448db7` |

The collector uses the full head of [sglang#56107](https://github.com/sgl-project/sglang/pull/56107).
That head contains its open dependency stack.

## Server

- Model: `Amazon-FMR/Ergo`.
- Hardware: MI355X.
- The initial comparison uses lossless MXFP4 experts.
- The first test does not enable DSpark or lossy W4A8 prefill.
- Use `--moe-runner-backend triton` to select the new MI355X MoE path.
- Set `SGLANG_ERGO_EXPERT_LARGE_CONFIG=wave2` to test two column groups per wave.
- Set `SGLANG_ERGO_EXPERT_LARGE_CONFIG=split2` to test workgroup split-K.
- The default value `wave4` preserves the upstream stack.
- MLflow: [wave2](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/201745293331688/runs/4f219e7c99fe4aeeb8bdec938131b8c9).
- MLflow: [split2](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/201745293331688/runs/9265ce3c14f44d76a76f599babfd5bf5).

## Warnings

- The stack targets TP4 and EP4.
- The stack is a draft and has several open dependencies.
- Recheck the official checkpoint revision before each run.
- `wave2` reduces C32 throughput by 2.47% to 3.91%.
- `split2` reduces C32 throughput by 0.76% to 0.92%.
