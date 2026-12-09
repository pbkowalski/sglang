# collector_261209_amazon_ergo_block4

This image enables the Amazon Ergo sharded accept kernel for DSpark block size 4.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261209_amazon_ergo_block4@sha256:c704fcff29dcac826570a61262ebf72606bd5658454daed2df68aba5644ff67e` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | 13 focused tests and end-to-end serving pass; performance regresses |

## Versions

| Part | Version | Source |
| --- | --- | --- |
| SGLang | `86c1f75a2c5622731712caa0a8cc63d54cf0678d` | this branch |
| SGLang base | `6c383e7e85130cc1702a2050bd26aa87f5926f59` | base image |
| AITER | `09497204a230a265b419f27965563ed5325c9562` | base image |
| Triton | `b7ddcf86c095de79527ba3098503e73158bb94bd` | base image |
| sgl-amd-mono | `cee3eb24dbba3d904b0fbe5fc649e7cf54d22696` | Pawel tuning branch |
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
| sgl-amd-mono | Variable sharded accept slots | `cee3eb24dbba3d904b0fbe5fc649e7cf54d22696` |

The collector uses the full head of [sglang#56107](https://github.com/sgl-project/sglang/pull/56107).
That head contains its open dependency stack.

## Server

- Model: `Amazon-FMR/Ergo`.
- Hardware: MI355X.
- The initial comparison uses lossless MXFP4 experts.
- The first test does not enable DSpark or lossy W4A8 prefill.
- Use `--moe-runner-backend triton` to select the new MI355X MoE path.
- Use `--speculative-dspark-block-size 4`.
- The change keeps block size 6 unchanged.
- MLflow: [block-4 A/B](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/201745293331688/runs/f1287e4a8d1d414bb97d0b69cb4d9f83).

## Warnings

- The stack targets TP4 and EP4.
- The stack is a draft and has several open dependencies.
- Recheck the official checkpoint revision before each run.
- Block 4 accepts 4.48 tokens versus 6.65 for block 6.
- Block 4 reduces throughput by 16.05%.
