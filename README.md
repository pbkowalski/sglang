# collector_261208_amazon_ergo_fused_finalizer

This image fuses the Amazon Ergo routed-expert RMSNorm and weighted sum into one Triton kernel.

| Item | Value |
| --- | --- |
| Image | `amdsiloai/sglang-private:collector_261208_amazon_ergo_fused_finalizer@sha256:5c9dcc817d4476aa977e0ba0d069858b82a0b2ed0d3481f798e0e8f5afbb5a94` |
| Base image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261206@sha256:94e01e5f83ad119935d9d92b7d1e99a3532f4b2248151bf585bda047076eda73` |
| Build files | [`collector/`](collector/): [`Dockerfile`](collector/Dockerfile) |
| Test | Six GPU regression cases pass; the end-to-end A/B is mixed |

## Versions

| Part | Version | Source | Change against the base image |
| --- | --- | --- | --- |
| SGLang | `9ed60e583b5493bc9ad32f25ad25c9d81fa27cf0` | this branch | Three Ergo ports and one finalizer fusion |
| SGLang base | `6c383e7e85130cc1702a2050bd26aa87f5926f59` | base image | none |
| AITER | `09497204a230a265b419f27965563ed5325c9562` | base image | none |
| torch | 2.11.0 | base image | none |
| Triton | `b7ddcf86c095de79527ba3098503e73158bb94bd` | base image | none |
| ROCm | 10.0 | base image | none |

## SGLang

| Commit | PR | PR head used | Change | Port | State |
| --- | --- | --- | --- | --- | --- |
| `90c393a4d3` | [sglang#54692](https://github.com/sgl-project/sglang/pull/54692) | stack commit `a8bece21d97f93d5c1b860f8c4032c4ebb0a6f2e` | Core model, protocol, and DSpark support | full stack revision | open |
| `209f0d2af1` | [sglang#54787](https://github.com/sgl-project/sglang/pull/54787) | `51a9982ed99d73f1e51abd06aeb153b3a3dc7533` | All-reduce expert parallelism | full | open |
| `ffc4d37231` | [sglang#54790](https://github.com/sgl-project/sglang/pull/54790) | `506976e295cfa16f61c1b6d859dfbd35f64506e3` | AMD MXFP4 ReLU² experts on AITER | full | open |
| `9ed60e583b` | [implementation branch](https://github.com/pbkowalski/sglang/tree/pkowalsk/ergo-fused-finalizer) | `9ed60e583b5493bc9ad32f25ad25c9d81fa27cf0` | Fuse the route finalizer | full | GPU test passed |

The image keeps the coherent Ergo stack from [sglang#54790](https://github.com/sgl-project/sglang/pull/54790).

## Server

- Model: `Amazon-FMR/Ergo`, revision `6c3135eb42c8ef2ae46eb693e1a503f57432ff26`.
- Topology: TP8 and EP8.
- Flags: `--moe-runner-backend aiter`, `--moe-a2a-backend none`, `--enable-shared-experts-attn-tp`.
- MLflow: [fused finalizer A/B](https://adb-4032599967441609.9.azuredatabricks.net/ml/experiments/201745293331688/runs/920d56abab0c4987b47df7dabdbd08b7).

## Build again

```bash
git clone --depth 1 --branch collector_261208_amazon_ergo_fused_finalizer https://github.com/pbkowalski/sglang.git
cd sglang
docker build --network=host -t amdsiloai/sglang-private:collector_261208_amazon_ergo_fused_finalizer collector/
```

## Warnings

- Throughput changes range from −1.16% to +1.93%.
- The result does not justify a candidate profile or an upstream PR.
- The current head of [sglang#54692](https://github.com/sgl-project/sglang/pull/54692) differs from the coherent AMD stack.
