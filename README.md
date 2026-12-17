# collector_261217_amazon_ergo_admission_diag

This image adds opt-in scheduler admission diagnostics to the tested Ergo stack.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261217_amazon_ergo_admission_diag@sha256:b2a7a38259876c6a135662f1384a471fd03fd6a3fa8b79c67d62315f6b8a8fcd` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | The no-DSpark and DSpark 8K/C32 admission runs pass |

## Versions

| Part | Version | Source |
| --- | --- | --- |
| SGLang | `7f796dbc31169a3a9e391b094578546190a1ffa4` | this branch |
| SGLang base | `6c383e7e85130cc1702a2050bd26aa87f5926f59` | base image |
| AITER | `09497204a230a265b419f27965563ed5325c9562` | base image |
| Triton | `b7ddcf86c095de79527ba3098503e73158bb94bd` | base image |
| FlyDSL | 0.5.0 | base image |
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
| SGLang | Allow whole-pass sequence parallelism without the microbatch exchange | `5d4a4c9285e6da46d3cdab44fc85be15b091fb8a` |
| SGLang | Add opt-in admission, KV-capacity, and retraction logs | `7f796dbc31169a3a9e391b094578546190a1ffa4` |
| sgl-amd-mono | Auxiliary stage timestamps | `dafd8da538da458469284d4f11220539c2643466` |

The collector starts from the tested head of [sglang#56107](https://github.com/sgl-project/sglang/pull/56107).
The admission diagnostics are off by default.

## Server

- Model: `Amazon-FMR/Ergo`.
- Hardware: MI355X.
- Use `--moe-runner-backend triton` to select the new MI355X MoE path.
- Set `SGLANG_ERGO_PREFILL_SEQ_PARALLEL=1`.
- Set `SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS=2048`.
- Set `SGLANG_ERGO_PREFILL_MICRO_BATCHES=0`.
- Set `SGLANG_ADMISSION_DIAG=1` only for a focused diagnostic.
- The [no-DSpark diagnostic](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/201745293331688/runs/97afba41efc64326a33564c6bfbc5839) passes.
- The [DSpark diagnostic](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/201745293331688/runs/8d1104276a5f4cd6a3dd933cc5ec28e9) passes.
- Both diagnostics show zero capacity failures and zero retractions.

## Warnings

- The stack targets TP4 and EP4.
- The stack is a draft and has several open dependencies.
- Recheck the official checkpoint revision before each run.
- The diagnostic result covers 8,192 input tokens and concurrency 32.
- `SGLANG_ERGO_PREFILL_MICRO_BATCHES=0` gives all sequence-parallel extends the whole-pass path.
- Admission logging adds per-step server output. Do not use it for a final performance result.
