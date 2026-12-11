# collector_261211_amazon_ergo_seq_whole_8k

This image uses whole-pass sequence parallelism for an 8k Ergo prefill.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261211_amazon_ergo_seq_whole_8k@sha256:ea361691d20cee1bf24be2d3293a7fa1fc6c349ca4db3a7e7149bee99b40fe9a` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | The split-boundary unit test and the cache-disabled 8k/C1 profile pass |

## Versions

| Part | Version | Source |
| --- | --- | --- |
| SGLang | `b076d37f85e5de83d86bbd4f8dd7813df804c2b9` | this branch |
| SGLang base | `6c383e7e85130cc1702a2050bd26aa87f5926f59` | base image |
| AITER | `09497204a230a265b419f27965563ed5325c9562` | base image |
| Triton | `b7ddcf86c095de79527ba3098503e73158bb94bd` | base image |
| sgl-amd-mono | `dafd8da538da458469284d4f11220539c2643466` | Pawel profile branch |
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
| SGLang | Exclude exactly 8,192 tokens from the two-microbatch path | `b076d37f85e5de83d86bbd4f8dd7813df804c2b9` |
| sgl-amd-mono | Auxiliary stage timestamps | `dafd8da538da458469284d4f11220539c2643466` |

The collector starts from the tested head of [sglang#56107](https://github.com/sgl-project/sglang/pull/56107).
The profile changes are off by default.

## Server

- Model: `Amazon-FMR/Ergo`.
- Hardware: MI355X.
- Use `--moe-runner-backend triton` to select the new MI355X MoE path.
- Set `SGLANG_ERGO_PREFILL_SEQ_PARALLEL=1`.
- Set `SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS=1024`.
- The cache-disabled 8k/C1 profile is in [MLflow](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/201745293331688/runs/68bb8a4dc5634c9898598b25dae8fdc5).
- TTFT changes from 504.6 ms to 436.8 ms.

## Warnings

- The stack targets TP4 and EP4.
- The stack is a draft and has several open dependencies.
- Recheck the official checkpoint revision before each run.
- The change applies only when the extend pass has exactly 8,192 tokens.
- Other sequence-parallel sizes keep the existing two-microbatch path.
