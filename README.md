# collector_261210_amazon_ergo_stage_profile

This image adds opt-in persistent-stage timestamps to the pinned best Amazon Ergo stack.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261210_amazon_ergo_stage_profile` (pending test) |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | Pending auxiliary timestamp and serving tests |

## Versions

| Part | Version | Source |
| --- | --- | --- |
| SGLang | `3e6c5476cffdb69da6c59da4091e25408e6edcd4` | this branch |
| SGLang base | `6c383e7e85130cc1702a2050bd26aa87f5926f59` | base image |
| AITER | `09497204a230a265b419f27965563ed5325c9562` | base image |
| Triton | `b7ddcf86c095de79527ba3098503e73158bb94bd` | base image |
| sgl-amd-mono | `b788868351dbae67f22d1423be09778912539741` | Pawel profile branch |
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
| SGLang | Opt-in serving stage logger | `3e6c5476cffdb69da6c59da4091e25408e6edcd4` |
| sgl-amd-mono | Auxiliary stage timestamps | `b788868351dbae67f22d1423be09778912539741` |

The collector starts from the tested head of [sglang#56107](https://github.com/sgl-project/sglang/pull/56107).
The profile changes are off by default.

## Server

- Model: `Amazon-FMR/Ergo`.
- Hardware: MI355X.
- Use `--moe-runner-backend triton` to select the new MI355X MoE path.
- Set `SGLANG_ERGO_STAGE_PROFILE=1` to enable stage records.
- Set `SGLANG_ERGO_STAGE_PROFILE_LIMIT` to bound samples for each row bucket.
- Set `SGLANG_ERGO_STAGE_PROFILE_PATH` for rank JSONL files.
- Disable CUDA graphs in profile runs.

## Warnings

- The stack targets TP4 and EP4.
- The stack is a draft and has several open dependencies.
- Recheck the official checkpoint revision before each run.
- Do not use the image for a result until the tests pass and the digest is recorded.
