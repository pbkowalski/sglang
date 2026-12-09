# collector_261209_amazon_ergo_no_ahead

This image disables preload-ahead scheduling in the persistent verify kernel.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261209_amazon_ergo_no_ahead` (pending test) |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | Pending MI355X correctness and performance tests |

## Versions

| Part | Version | Source |
| --- | --- | --- |
| SGLang | `baab9f478c4d03543153141c9d92c38f5ca8a8bb` | this branch |
| SGLang base | `6c383e7e85130cc1702a2050bd26aa87f5926f59` | base image |
| AITER | `09497204a230a265b419f27965563ed5325c9562` | base image |
| Triton | `b7ddcf86c095de79527ba3098503e73158bb94bd` | base image |
| sgl-amd-mono | `cd1890e11a88e408ffe1e036958d31d1be1c7a12` | Pawel tuning branch |
| torch | 2.11.0 | base image |
| ROCm | 10.0 | base image |

## Open changes

| Project | Change | Pin |
| --- | --- | --- |
| SGLang | [sglang#56107](https://github.com/sgl-project/sglang/pull/56107), runtime stack | base `86c1f75a2c5622731712caa0a8cc63d54cf0678d` |
| SGLang | [sglang#56106](https://github.com/sgl-project/sglang/pull/56106), model fast paths | included in the stack |
| SGLang | [sglang#56093](https://github.com/sgl-project/sglang/pull/56093), MI355X MoE kernels | included in the stack |
| SGLang | [sglang#56092](https://github.com/sgl-project/sglang/pull/56092), boundary and attention kernels | included in the stack |
| sgl-amd-mono | [sgl-amd-mono#291](https://github.com/sgl-project/sgl-amd-mono/pull/291), low-batch launches | `7a6dc1e774a95986c77e674862b1893ce0c05267` |
| sgl-amd-mono | Verify preload schedule | `cd1890e11a88e408ffe1e036958d31d1be1c7a12` |
| SGLang | Front issue-ahead override | `baab9f478c4d03543153141c9d92c38f5ca8a8bb` |

The collector adds one scheduling override after the full head of [sglang#56107](https://github.com/sgl-project/sglang/pull/56107).
The PR head contains its open dependency stack.

## Server

- Model: `Amazon-FMR/Ergo`.
- Hardware: MI355X.
- The initial comparison uses lossless MXFP4 experts.
- The first test does not enable DSpark or lossy W4A8 prefill.
- Use `--moe-runner-backend triton` to select the new MI355X MoE path.
- Set `SGLANG_ERGO_VERIFY_AHEAD=0` to disable preload-ahead scheduling.
- Set `SGLANG_ERGO_FRONT_AHEAD=0` with it.
- The default value is 1.
- The default values preserve [sgl-amd-mono#291](https://github.com/sgl-project/sgl-amd-mono/pull/291).

## Warnings

- The stack targets TP4 and EP4.
- The stack is a draft and has several open dependencies.
- Recheck the official checkpoint revision before each run.
- Do not use the image for a result until the tests pass and the digest is recorded.
