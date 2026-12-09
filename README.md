# collector_261209_amazon_ergo_front_schedule

This image tunes front scheduling inside the Amazon Ergo persistent verify kernel.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261209_amazon_ergo_front_schedule@sha256:b34c51fecc9ca35f7bf3bb6d5c4527da41cc524048b68673d49aaf46e69a620d` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | Both flags pass 10 GPU tests. Warm-front regresses throughput by 5.09%. Head-front changes throughput by +0.10%. |

## Versions

| Part | Version | Source |
| --- | --- | --- |
| SGLang | `86c1f75a2c5622731712caa0a8cc63d54cf0678d` | this branch |
| SGLang base | `6c383e7e85130cc1702a2050bd26aa87f5926f59` | base image |
| AITER | `09497204a230a265b419f27965563ed5325c9562` | base image |
| Triton | `b7ddcf86c095de79527ba3098503e73158bb94bd` | base image |
| sgl-amd-mono | `c0933b58d71a1597f24b30c16647bee0b91c7655` | Pawel tuning branch |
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
| sgl-amd-mono | Verify front scheduling flags | `c0933b58d71a1597f24b30c16647bee0b91c7655` |

The collector uses the full head of [sglang#56107](https://github.com/sgl-project/sglang/pull/56107).
That head contains its open dependency stack.

## Server

- Model: `Amazon-FMR/Ergo`.
- Hardware: MI355X.
- The initial comparison uses lossless MXFP4 experts.
- The first test does not enable DSpark or lossy W4A8 prefill.
- Use `--moe-runner-backend triton` to select the new MI355X MoE path.
- Set `SGLANG_ERGO_WARM_FRONT=1` to warm front weights during waits.
- Set `SGLANG_ERGO_HEAD_FRONT=1` to share front work with head workgroups.
- The default values preserve [sgl-amd-mono#291](https://github.com/sgl-project/sgl-amd-mono/pull/291).

## Result

The test uses DSpark with 8192 input tokens, 100 output tokens, and concurrency 1.

| Arm | Throughput | TTFT | TPOT | Accept length | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Default | 184.9553 tok/s | 350.7369 ms | 1.5862 ms | 6.65 | keep |
| Warm-front | 175.5472 tok/s | 350.6997 ms | 1.8744 ms | 6.65 | reject |
| Head-front | 185.1503 tok/s | 349.9441 ms | 1.5895 ms | 6.65 | neutral |

Keep the default front schedule.

## Warnings

- The stack targets TP4 and EP4.
- The stack is a draft and has several open dependencies.
- Recheck the official checkpoint revision before each run.
