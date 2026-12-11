# collector_261211_amazon_ergo_seq_whole_8k

This image uses whole-pass sequence parallelism for an 8k Ergo prefill.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261211_amazon_ergo_seq_whole_8k@sha256:8da56444d1ee7f129fde0eb1443abe0e1eb6e1a7bdc219c38c90af1236c06027` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | The split-boundary unit test and the cache-disabled 8k/C1 profile pass |

## Versions

| Part | Version | Source |
| --- | --- | --- |
| SGLang | `5d4a4c9285e6da46d3cdab44fc85be15b091fb8a` | this branch |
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
| SGLang | Allow whole-pass sequence parallelism without the microbatch exchange | `5d4a4c9285e6da46d3cdab44fc85be15b091fb8a` |
| sgl-amd-mono | Auxiliary stage timestamps | `dafd8da538da458469284d4f11220539c2643466` |

The collector starts from the tested head of [sglang#56107](https://github.com/sgl-project/sglang/pull/56107).
The profile changes are off by default.

## Server

- Model: `Amazon-FMR/Ergo`.
- Hardware: MI355X.
- Use `--moe-runner-backend triton` to select the new MI355X MoE path.
- Set `SGLANG_ERGO_PREFILL_SEQ_PARALLEL=1`.
- Set `SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS=2048`.
- Set `SGLANG_ERGO_PREFILL_MICRO_BATCHES=0`.
- The cache-disabled 8k/C1 profile is in [MLflow](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/201745293331688/runs/79039fa7e5714defbf383cfc5b04192d).
- The final OOB sweep is in [MLflow](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/201745293331688/runs/420db003204647f4a20e8cd19b5fd28b).
- The 8k throughput geomean improves by 5.02%.
- GSM8K flexible-extract is 97.19%.

## Warnings

- The stack targets TP4 and EP4.
- The stack is a draft and has several open dependencies.
- Recheck the official checkpoint revision before each run.
- The measured result covers exactly 8,192 input tokens.
- `SGLANG_ERGO_PREFILL_MICRO_BATCHES=0` gives all sequence-parallel extends the whole-pass path.
