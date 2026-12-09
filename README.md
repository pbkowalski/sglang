# collector_261209_amazon_ergo_x_copies

This image tunes the number of copies of the front input rows.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261209_amazon_ergo_x_copies@sha256:a2544667abc8199fc747c075b55271f3914b84806c59e496181ab2332bb7c81b` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | Copy counts 2, 4, and 8 each pass 25 GPU tests. All performance changes are neutral or worse. |

## Versions

| Part | Version | Source |
| --- | --- | --- |
| SGLang | `86c1f75a2c5622731712caa0a8cc63d54cf0678d` | this branch |
| SGLang base | `6c383e7e85130cc1702a2050bd26aa87f5926f59` | base image |
| AITER | `09497204a230a265b419f27965563ed5325c9562` | base image |
| Triton | `b7ddcf86c095de79527ba3098503e73158bb94bd` | base image |
| sgl-amd-mono | `b955cd4434241b096a598fd4190111c85808f190` | Pawel tuning branch |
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
| sgl-amd-mono | Verify input copies | `b955cd4434241b096a598fd4190111c85808f190` |

The collector uses the full head of [sglang#56107](https://github.com/sgl-project/sglang/pull/56107).
That head contains its open dependency stack.

## Server

- Model: `Amazon-FMR/Ergo`.
- Hardware: MI355X.
- The initial comparison uses lossless MXFP4 experts.
- The first test does not enable DSpark or lossy W4A8 prefill.
- Use `--moe-runner-backend triton` to select the new MI355X MoE path.
- Set `SGLANG_ERGO_X_COPIES` to 1, 2, 4, or 8.
- The default value is 1.
- The default values preserve [sgl-amd-mono#291](https://github.com/sgl-project/sgl-amd-mono/pull/291).

## Result

The test uses DSpark with 8192 input tokens, 100 output tokens, and concurrency 1.

| Copies | Throughput | TTFT | TPOT | Accept length | Result |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 184.9553 tok/s | 350.7369 ms | 1.5862 ms | 6.65 | keep |
| 2 | 185.0495 tok/s | 349.7889 ms | 1.5932 ms | 6.65 | neutral |
| 4 | 184.1191 tok/s | 351.5734 ms | 1.6017 ms | 6.65 | neutral |
| 8 | 183.9147 tok/s | 350.3719 ms | 1.6204 ms | 6.65 | reject |

Keep one input-row copy.

## Warnings

- The stack targets TP4 and EP4.
- The stack is a draft and has several open dependencies.
- Recheck the official checkpoint revision before each run.
