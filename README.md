# collector_261209_amazon_ergo_qkv_at

This image tunes the QKV weight issue point in the persistent verify kernel.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261209_amazon_ergo_qkv_at@sha256:839ffb1c46103985c257b3019bd3d43db412ca886a3100fa581a745c4b58d0dc` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | Issue-at-wait passes 13 GPU tests. Its performance change is neutral. |

## Versions

| Part | Version | Source |
| --- | --- | --- |
| SGLang | `86c1f75a2c5622731712caa0a8cc63d54cf0678d` | this branch |
| SGLang base | `6c383e7e85130cc1702a2050bd26aa87f5926f59` | base image |
| AITER | `09497204a230a265b419f27965563ed5325c9562` | base image |
| Triton | `b7ddcf86c095de79527ba3098503e73158bb94bd` | base image |
| sgl-amd-mono | `9f9dfea5c789b1c5c30570174d304119fef0748e` | Pawel tuning branch |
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
| sgl-amd-mono | Verify QKV issue point | `9f9dfea5c789b1c5c30570174d304119fef0748e` |

The collector uses the full head of [sglang#56107](https://github.com/sgl-project/sglang/pull/56107).
That head contains its open dependency stack.

## Server

- Model: `Amazon-FMR/Ergo`.
- Hardware: MI355X.
- The initial comparison uses lossless MXFP4 experts.
- The first test does not enable DSpark or lossy W4A8 prefill.
- Use `--moe-runner-backend triton` to select the new MI355X MoE path.
- Set `SGLANG_ERGO_VERIFY_QKV_AT=wait` to issue the QKV weights at the input wait.
- The default value is `route_sum`.
- The default values preserve [sgl-amd-mono#291](https://github.com/sgl-project/sgl-amd-mono/pull/291).

## Result

The tests use DSpark with 8192 input tokens and 100 output tokens.

| Concurrency | Issue point | Throughput | TTFT | TPOT | Accept length | Result |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | Route sum | 184.9553 tok/s | 350.7369 ms | 1.5862 ms | 6.65 | keep |
| 1 | Input wait | 185.0706 tok/s | 350.7861 ms | 1.5819 ms | 6.65 | neutral |
| 32 | Route sum | 154.0602 tok/s | 15311.9197 ms | 1.6086 ms | 6.5956 | keep |
| 32 | Input wait | 153.9175 tok/s | 15324.3388 ms | 1.6207 ms | 6.5707 | neutral |

Keep the route-sum issue point.

## Warnings

- The stack targets TP4 and EP4.
- The stack is a draft and has several open dependencies.
- Recheck the official checkpoint revision before each run.
