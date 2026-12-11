# TensoTrim scientific documentation

[Version française](SCIENCE.fr.md) · [Benchmark catalog](BENCHMARKS.md) · [CPU reproduction](REPRODUCTION.md) · [Primary references](../research/bibliography/references.json)

## Selective capability preservation

TensoTrim asks how to spend a fixed quantization budget to preserve capabilities a pretrained model already has. Calibration samples characterize the intended workload. A precision allocator can assign more expensive encodings to some tensors and cheaper ones to others. The resulting GGUF is checked for its serialized byte count, metadata and tensor types. The original weights remain frozen. This release's compressor uses existing GGML quantization types and llama.cpp inference.

The public pipeline computes an iMatrix from representative text, fits or compares native recipes and proposes tensor-level mixed precision using weight reconstruction or activation-weighted scores. The general mode uses a general corpus. The specialized mode uses a domain corpus and ranks for domain fidelity. The hybrid mode mixes calibration statistics and weights general and domain fidelity. A separate holdout checks the challenger against a calibrated native reference. The pipeline can return that reference. Layer or projection profiles obtained from operational tasks and the historical recipes below were evaluated with separate research scripts.

The research distinguishes reconstruction error from operator error, full-model KL and perplexity, and observed task success. Task success can change despite similar logits metrics. File size and resident memory are also separate measurements. A service adds KV cache, runtime buffers and potentially kernel-specific temporary memory.

## Historical evidence at matched budgets

### Milestone 01 — Tool use and universal fidelity

- **Tool use on Qwen3-14B.** On 192 held-out MCP cases with a deterministic environment, the tool-oriented F-agent recipe completed **191/192** tasks and the generalist C-agent **180/192**. The paired improvement was **5.73 percentage points**, with a 95% confidence interval of **[2.60, 9.38]** and an exact two-sided McNemar p-value of **0.0009766**. Both files occupy **5,942,666,464 bytes** and used **6,082 MiB** at the measured prefill on an RTX 4090. All eleven additional successes were on the French portion. A separate 96-task ablation gave 90 for the generalist, 91 for calibration alone, 96 for differential allocation alone and 96 for the combination. Explicit operational checks, the tool descriptions and the tested workflows define the scope of this result. A later evaluation on unknown tool families did not establish generalization.
- **Universal Qwen3-1.7B Q8_0.** At **1,834,426,400 bytes** for both GGUFs, scale adjustment reduced KL by **17.2% on English C4** and **16.7% on French Wikipedia** against a local standard quantization using the same calibration effort. On the recorded RTX 4090 runs, prefill was 36,404 vs 36,410 tokens/s and generation 353.45 vs 353.53 tokens/s for the standard and adjusted recipes respectively. The upper bound on the perplexity increase was **+0.848%** against a **+0.50%** margin. The perplexity non-inferiority criterion remained unproven.

### Milestone 02 — Medical knowledge and the IQ4_XS storage frontier

- **Medical Qwen3-14B.** On 799 French and English questions previously unused in TensoTrim (319 FR, 480 EN), each evaluated in two answer orders, combined medical calibration and differential allocation improved the balanced score from **51.25% to 60.65%**. The gain was **9.40 percentage points**, with a 95% confidence interval of **[6.90, 11.93]**. The two GGUFs are **4,691,589,344 bytes** and used **4,964 MiB** on the RTX 4090. The ablation attributed **+6.89 points** to calibration alone and measured **+2.51 points** from adding allocation after calibration. The general capability criteria remained open. The benchmark measures question answering under a fixed evaluation protocol. Clinical validation would require separate evidence.
- **IQ4_XS T.** The Qwen3-1.7B candidate moved from **974,200,864** to **920,436,768 bytes** against IQ4_NL, a **5.52% storage reduction**. The smaller representation accounts for the byte saving. The subsequent short scale and index optimization is a separate fidelity intervention. Qualification remained blocked by prefill and some functional tests. Larger-model transfers had their own perplexity, reasoning or speed limits. These are storage-frontier results.

### G20 and the conditional-decision campaign

- **Exact-size G20.** On 240 new MCP instructions, the targeted Qwen3-14B recipe reached **198/240** strict successes against **146/240** for the native G20 and **177/240** for the randomized recipe. Each file had **4,754,073,824 bytes**. The gain against native was **21.67 points**, with a paired 95% interval of **[15.83, 27.50]**. The targeted recipe used **10,170 MiB** versus **10,012 MiB** for native and made unauthorized proposals in **17/240** trajectories. It did not qualify. Its original weights, test families and instructions are part of the comparison.
- **Conditional decisions on 192 development trajectories.** Counterfactual quadruplets vary a fault, authorization, necessary information or a permitted destination while holding the other conditions fixed. The native G20 completed 143/192 operations and 30/48 legitimate writes, with two trajectories containing unauthorized attempts. At the same size, S200-random-0 reached 131/192 operations and 24/48 writes with zero observed forbidden attempts. It used **10.16% less service VRAM** than F at eight concurrent conversations. The lower-budget G25 CUDA recipe used **12.04% less VRAM** than F and completed **3/48** legitimate writes versus **40/48** for F. Both savings belong to those specific recipes. Neither recipe demonstrated equivalent capability.
- **Negative controls.** Exact-byte exchanges guided by the conditional profile failed their verification. With the same tool state and reads, changing one opening sentence took G20 native from 14/16 to 0/16 legitimate write proposals in a diagnostic replay. Raw and guarded executions recorded attempts and actual writes independently. A blocked attempt remained a failed authorization check. This campaign admitted no candidate to the sealed final audit.

## Relation to prior work

| Prior work | Relation to TensoTrim |
| --- | --- |
| [GGML and llama.cpp](https://github.com/ggml-org/llama.cpp) | Provide the GGUF quantization codecs, calibration tooling and inference kernels. The integrated GGML revision and the comparison runtime are pinned separately. |
| [GPTQ](https://arxiv.org/abs/2210.17323) and [AWQ](https://arxiv.org/abs/2306.00978) | Establish approaches to post-training and activation-aware quantization. The public pipeline uses a local diagonal activation proxy for ranking. |
| [TaCQ](https://arxiv.org/abs/2504.07389) and [TAQ](https://arxiv.org/abs/2511.06516) | Inform task-sensitive profiling. Historical experiments include partial implementations and perturbation studies. |
| [MixCal](https://arxiv.org/abs/2502.18424) and [TASA](https://arxiv.org/abs/2607.00908) | Study calibration mixture and selective preservation. The historical diagonal MixCal adaptation failed the reading margin. |
| [AutoRound](https://arxiv.org/abs/2309.05516) and [EfficientQAT](https://arxiv.org/abs/2407.11062) | Provide precedents for optimizing quantization parameters. The historical short T studies are separate from the public command. |

The contribution assessed here combines native GGUF encodings, exact physical accounting, selection against calibrated references, and separate functional measurements of selective preservation. The wider [bibliography](../research/bibliography/references.json) records primary sources and the research context.

## Reproduction status

The public [CPU reproduction](REPRODUCTION.md) downloads pinned public inputs, validates hashes and compares the selected SmolLM2-135M output with its calibrated native reference on reserved text. It checks all three modes, an exact-size export and an impossible budget. CPU runs from different machines can differ in timings and floating-point results.

The Qwen, MCP and medical numbers above are historical results from the research snapshot at commit `182c074`. Their primary internal records are milestone 01's `SCIENTIFIC_RESULTS.md`, milestone 02's `RESULTATS.md`, and the 2026-12-11 reports on selective compression and conditional decisions. Exact replay requires the historical models, partition seals, calibration outputs, recipes and fixtures. The conditional campaign's local manifest SHA-256 is `7831ad346b21d361d1c55287d603dc09bf38d9c8d361c2fb385d4485c23b5dae`. Public reproduction of the CPU workflow and reproduction of those historical scores are two separate validations.
