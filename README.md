# collector_261211_amazon_ergo_stage_profile_fix

This image fixes opt-in persistent-stage timestamps in the pinned best Amazon Ergo stack.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261211_amazon_ergo_stage_profile_fix@sha256:01a2a9cf867dca98c0bf0e6de2f126c6d5c9f040d7947f2d8e56a8295d340d4b` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | Nine focused tests and the rows-56 SWA and global timestamp tests pass |

## Versions

| Part | Version | Source |
| --- | --- | --- |
| SGLang | `d6b794f716c6c01991255ee82e6ee4f9c87026af` | this branch |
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
| SGLang | Fixed 100 MHz conversion and bounded repeated samples | `d6b794f716c6c01991255ee82e6ee4f9c87026af` |
| sgl-amd-mono | Auxiliary stage timestamps | `dafd8da538da458469284d4f11220539c2643466` |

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
- The rows-56 direct profiles are in [MLflow](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/201745293331688/runs/e157441ea7c8463987c4f99cc7eaec5b/artifacts).

## Warnings

- The stack targets TP4 and EP4.
- The stack is a draft and has several open dependencies.
- Recheck the official checkpoint revision before each run.
- Serving stage profiling blocks health above the rows-14 bucket.
- Use the direct rows-56 tests until the serving synchronization bug is fixed.
