# QuantBySkill benchmark catalog

[Français](BENCHMARKS.fr.md) · [Methods and protocols](SCIENCE.md) · [CPU reproduction](REPRODUCTION.md)

The three research snapshots contain **45 measurement reports**. A report can cover several models, budgets or controls. This catalog summarizes the main benchmark suites. The public release reproduces the SmolLM2-135M CPU comparison. The other measurements come from research archives and require their original artifacts for an identical replay.

## Release validation and CPU comparison

| Benchmark | Main measurement | Result and scope |
| --- | --- | --- |
| QuantBySkill 0.1.0, SmolLM2-135M, WikiText-2 | Generic CPU build, GGUF reader, solver and end-to-end compression | 2 CTest checks and 23 Python tests passed. All three modes retained the calibrated reference at **105,999,904 bytes** under a 106 MB ceiling. The exact-size export gives **105,453,856 bytes** and the one-byte ceiling is rejected. |
| SmolLM2-135M, native CPU methods | Q4_0 and Q4_K_M with and without iMatrix, then llama.cpp byte targeting | At an exact **105,453,856-byte** budget, KL is **0.035557** for calibrated Q4_K_M and **0.023384** for automatic llama.cpp selection. This result belongs to the native reference. |
| SmolLM2-135M, tensor-level allocation | Weight-error and activation-weighted proxies at a fixed budget | Test holdout KL is **0.025846** for the weight proxy, **0.035557** for calibrated Q4_K_M and **0.023384** for the automatic native reference. The ranking depends on the comparator. |
| SmolLM2-360M and OPT-125M, error compensation | GPTQ versus round-to-nearest (RTN) with a calibrated GGUF reference | On SmolLM2-360M, GPTQ reduces KL by **26.7%** against RTN with a one-byte size difference. The calibrated GGUF leads this local comparison. |

The [reproduction guide](REPRODUCTION.md) gives commands and input hashes for the public benchmark. The three historical CPU comparisons have their own corpus and reference settings.

## General fidelity, storage and throughput

| Benchmark | Main measurement | Result and scope |
| --- | --- | --- |
| Qwen3-1.7B Q8_0 against the official file | KL on WikiText-2, English C4 and French Wikipedia, HellaSwag, and RTX 4090 throughput | **32–33% lower KL** at **1,834,426,016 bytes**. Both recipes score **286/512** on HellaSwag and generate about **355 tokens/s**. |
| Qwen3-1.7B Q8_0 against local quantization | Matched calibration effort and **1,834,426,400-byte** file size | **17.2% lower KL** on English C4 and **16.7% lower** on French Wikipedia. The upper bound on perplexity exceeds the preset margin. |
| Qwen3-1.7B Q4_0, index and scale optimization | KL at **974,200,864 bytes** against Q4_0 with iMatrix | Alternating optimization reduces KL by **6.57%** on English C4 and **7.09%** on French Wikipedia. |
| Qwen3-1.7B IQ4_NL | Short optimization with ARC-Easy, permuted BoolQ and free-generation GSM8K controls | The 24-step T recipe gives **3.33% lower English KL** on the consolidation holdout. The French effect is uncertain and joint qualification remains open. |
| Qwen3-1.7B IQ4_XS T | Storage, prefill, generation, OpenBookQA, BoolQ and GSM8K against IQ4_NL | **5.52% less storage** and **50 MiB less VRAM**. Prefill and some task tests fall outside the margins. |
| IQ4_XS T transfer to Qwen3-8B and 14B | Storage, VRAM, perplexity, task performance and throughput | **5.55% less storage** at both sizes, with **226 MiB** and **418 MiB** less VRAM on the respective runs. Perplexity, reasoning or speed criteria block qualification, depending on the campaign. |

## Language, calibration and knowledge

| Benchmark | Main measurement | Result and scope |
| --- | --- | --- |
| French priority on Qwen3-0.6B and Olala Mini 7A1B | KL and native inference against official GGUFs | On Olala, 75% French calibration windows lower French Wikipedia KL by **5.2%** versus OVH, with a paired bound compatible with zero effect. English KL increases. |
| Exact-size Olala Q8_0 with and without iMatrix | Rescaling only the output or 195 tensors, with French and English controls | The 50% French iMatrix lowers French Wikipedia KL by **7.6%** against uniform rescaling across 195 tensors. The point estimate of **1.8%** lower FLORES KL remains uncertain. |
| Olala, FR/EN medical specialization | Multiple choice and BF16 fidelity with Q8_0 and mixed Q4 | Medical mixed Q4 scores **127/622** in French and **423/878** in English, against **127/622** and **416/878** for general mixed Q4 at equal size. The result describes those questions. |
| Olala, French hosting and VoIP support | Paired diagnostics on 64 synthetic tickets, file size and service VRAM | **45/64** for original BF16, **40/64** for official Q8_0 safe2 and **45/64** for mixed Q4. The Q4 uses **5,386 MiB**, down from **6,984 MiB** for Q8_0. [Details](SCIENCE.md#olala-q4-on-french-support-tickets) |
| Calibration volume and representativeness | **4,096 to 262,144 tokens**, several resamples and text genres on Qwen3 and SmolLM2 | The cost rule selects 4,096 tokens in the tested configuration. Results vary with the sample and domain. |
| Medical model comparison | Qwen3-8B, Qwen3-14B, Qwen3.5-9B and MedPsy-4B | In the first 8B study, medical calibration lowers medical KL by **10.5%**, with the same overall score as general 8B against MedPsy-4B. In the first 14B audit, the effect of medical recipes within the same model remains uncertain. |
| Confirmed medical ablation in milestone 02 | Calibration only, allocation only, combined and hybrid on 799 FR/EN questions | **+9.40 points** at equal size and VRAM. Calibration alone adds **6.89 points** and adding allocation after calibration adds **2.51 points**. Reduced-memory comparisons and general capabilities have separate criteria. |

## Agents and conditional decisions

| Benchmark | Main measurement | Result and scope |
| --- | --- | --- |
| Qwen3-14B, milestone 01 MCP replication | Strict success, ablation and RTX 4090 throughput | **191/192 vs 180/192** at equal size and VRAM. On another 96 tasks, the ablation goes from 90 generalist successes to 91 with calibration only and 96 with allocation or the combination. |
| Qwen3-14B against fine-tuned xLAM-2-3B | 64-task audit, VRAM, prefill and generation | **64/64 vs 15/64** strict successes, **6,082 vs 6,502 MiB**, **98.9 vs 96.0 tokens/s** in generation. xLAM has faster prefill and higher concurrent generation throughput. |
| New MCP servers and BF16 failures | Transfer to unseen families and replay with the original model | Both milestone variants score **48/96** on the new-tool audit. BF16 completes some difficult publication tasks and also struggles with certain families. |
| Capability profiling, recovery and interventions | Identical histories, projection ablations and BF16/GGUF weight injections | Probes isolate differences in tool selection, arguments and recovery. Restoring blocks 18, 22 and 28 does not establish a functional gain. |
| Decision divergences and margins | Causal replay, then **2,016 tasks** to test a GuidedQuant-inspired signal | Substituting the divergent decision restores **11/11** operations, against an admission threshold of 12. Gradients predict perturbation magnitude more reliably than useful direction. |
| Curvature and direct search | Signed predictions, measured changes, conditional exchanges and random search | Second order gets the sign right in **12/12** diagnostic directions. It does not yield better recipes in the tested space. |
| Targeted G20 at equal bytes | Native and randomized controls, unauthorized proposals counted separately | **198/240**, against **146/240** for native and **177/240** for randomized. The authorization gate rejects the candidate. |
| G20 without the IQ1_M overhead and compensated G25 | Service VRAM at eight conversations and verified writes | **10.16%** and **12.04% less VRAM** than F for two different recipes. They make **24/48** and **3/48** legitimate writes on the conditional development suite, versus **40/48** for BF16. |
| Conditional contrasts with identical histories | Quadruplets, server rejection, raw and guarded controls, reversible exchanges | Changing one opening sentence takes native G20 from **14/16 to 0/16** legitimate write proposals. Exchanges miss the confirmation criteria. |

These agent evaluations use isolated test environments. Unauthorized attempts remain counted if the simulator blocks the write.

## Selection, experimental representations and kernels

| Benchmark | Main measurement | Result and scope |
| --- | --- | --- |
| Adaptive engine on Qwen3-1.7B | llama.cpp byte targeting, best presets, random, solver and progressive selection under the same ceiling | All **five policies** keep the same calibrated native reference in all three modes. The benchmark also measures search cost and selection regret. |
| Diagonal MixCal and differential allocation replay | Calibration statistics and equal-budget ablations | The MixCal pilot lowers English KL and misses the reading margin. Replaying medical exchanges on a new holdout does not confirm the historical gain. |
| Intra-tensor codecs and activation Gram | NZ_Q3_R2, NZ_MIX4, regional budgets, block covariances and equal-size precision selection | The pilots compare local error, logits and actual encoding cost. Gains depend on the tensors, profiles and comparators. |
| AQLM dictionaries and full CPU model | Additive prefixes, selection on SmolLM2, and direct measurements at 2, 2.5 and 3 bits | The full-model study profiles **272 tensors** and generates **633 archives** for 211 matrices. It measures FP32 replay and AVX2 kernel cost separately. |
| Inter-tensor sharing and equivalent transformations | Shared dictionaries or bases, Q/K and V/O rotations, re-encoding and recalibration | Experiments measure serialized costs and post-transformation fidelity. Improving one projection does not guarantee a better full GGUF. |
| AVX2 kernels, placement and orchestration | Scalar computation, grouped accumulation, reversible changes and latency | The first MIX4 pilot measures a KL gain against IQ4_NL on three tensors, while the isolated mixed operation runs slower. |
| Entropy compression | Byte transposition and lossless size reduction, verified by SHA-256 | **3.30–3.32% less storage** on two calibrated GGUFs. Decoding cost is measured separately. |

## Provenance

The **45 reports** are measurement documents under `research/benchmarks/` at commits `182c074`, `11ddd1a` and `2bc6d4f`. The count excludes reproduction guides and protocols, and deduplicates reports shared by branches. The associated archives retain the full runs, models, corpora, settings, raw measurements and verdicts. [Scope of published results](SCIENCE.md#reproduction-status)
