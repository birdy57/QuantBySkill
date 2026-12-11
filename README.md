# QuantBySkill by Connectiva

[Français](README.fr.md) · [Benchmark catalog](docs/BENCHMARKS.md) · [Scientific documentation](docs/SCIENCE.md) · [Reproduction guide](docs/REPRODUCTION.md)

**Adaptive GGUF compression with selective capability preservation.** QuantBySkill searches for a quantized model within a file-size budget. Supply examples from a domain to prioritize capabilities the model already has, such as medical knowledge, technical reading or tool use. The compressor changes quantization and precision allocation without fine-tuning the original weights.

Developed by **Stéphane Guth**.

## Tests and results

**Release validation on CPU.** The 2 CTest checks and 23 Python tests passed. On SmolLM2-135M, all three modes produced a validated GGUF under the **106 MB** ceiling and retained the calibrated llama.cpp reference. The advanced solver also exported a GGUF at exactly **105,453,856 bytes**. The compressor rejected an impossible one-byte ceiling. [Reproduce the CPU tests](docs/REPRODUCTION.md#run-and-read-the-comparison)

### Research benchmarks

| Evaluation | Result against the reference | Conditions and limits |
| --- | --- | --- |
| **Tool use on Qwen3-14B** | **191/192 MCP tasks vs 180/192**, a gain of **5.73 points** (95% CI **[2.60, 9.38]**) | Same GGUF size and VRAM. Later tests on unknown tool families did not establish generalization. |
| **Medical knowledge on Qwen3-14B** | **60.65% vs 51.25%** on 799 bilingual questions, a gain of **9.40 points** (95% CI **[6.90, 11.93]**) | Same GGUF size and VRAM. General capability criteria remained open. |
| **Olala Mini 7A1B on French support tickets** | Mixed Q4 scores **45/64**, matching the original BF16 total and exceeding the official Q8_0's **40/64** on this panel. | **32.3% less storage and 22.9% less VRAM** than Q8_0. Generation was slower. [Method and uncertainty](docs/SCIENCE.md#olala-q4-on-french-support-tickets) |
| **G20 targeted tool use on Qwen3-14B** | **198/240 vs 146/240** strict successes against native G20 | Same GGUF size. The targeted recipe used 158 MiB more VRAM and failed the authorization gate with 17 trajectories containing a forbidden proposal. |
| **Universal Qwen3-1.7B Q8_0** | **17.2% lower KL on English C4** and **16.7% lower on French Wikipedia** | Same GGUF size and calibration effort as the local reference. Perplexity non-inferiority was not established. |
| **MCP audit against fine-tuned xLAM-2-3B** | **64/64 vs 15/64** strict successes for Qwen3-14B F-agent | 6,082 vs 6,502 MiB of VRAM on RTX 4090. xLAM has faster prefill. |
| **Qwen3-1.7B IQ4_XS T** | **5.52% less storage** and **50 MiB less VRAM** against IQ4_NL | OpenBookQA, BoolQ and GSM8K were measured. Prefill and some task tests block qualification. |

The task results above use research recipes. The public domain modes use corpus-guided calibration and mixed precision, with a separate confirmation corpus. [Scientific protocols, evidence and limits](docs/SCIENCE.md)

**Beyond this table.** The catalog covers **45 archived measurement reports**, including CPU and CUDA comparisons, prefill and generation, calibration ablations, and results below the qualification thresholds. [Browse the benchmarks](docs/BENCHMARKS.md)

## How compression works

The command validates candidate GGUF files and measures their logits against the full-precision model. It compares with calibrated llama.cpp candidates and retains the calibrated reference when a challenger misses the confirmation criteria.

| Mode | How it selects a recipe |
| --- | --- |
| `universal` (default) | Calibrates on a general corpus and selects for general fidelity. |
| `specialized` | Calibrates on a domain corpus and ranks for domain fidelity, with general and domain checks on the reserved text. |
| `hybrid` | Mixes the general and domain calibration statistics and balances their fidelity objectives. |

## Build on Linux x86-64

Requires a C++20 compiler, CMake 3.24 or newer, Ninja, Git, the OpenSSL 3 development headers and [uv](https://docs.astral.sh/uv/) for the Python 3.12 environment. The commands below use the CPU. The CMake build fetches the pinned GGML source and the second script builds the pinned llama.cpp tools.

```bash
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 4
scripts/build-tools.sh

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
ctest --test-dir build/native --output-on-failure
.venv/bin/python -m unittest discover -s benchmarks
```

With a compatible existing llama.cpp build, pass its tools directory with `--bin`. See the [reproduction guide](docs/REPRODUCTION.md) for a complete example with a pinned public SmolLM2-135M model and WikiText-2.

## Compress a GGUF under a size limit

Start with a single-file F32, F16 or BF16 GGUF and three distinct UTF-8 corpus files. Selection chooses a candidate and the reserved holdout checks it. If you have an additional independent audit corpus, supply it with `--final-holdout`.

```bash
.venv/bin/python benchmarks/compress_llm.py model-bf16.gguf results/universal \
  --calibration data/general/calibration.txt \
  --selection data/general/selection.txt \
  --holdout data/general/holdout.txt \
  --max-bytes 5000000000 --bin build/llama-cpu/bin
```

For a technical support domain, add the following options and choose a fresh output directory. The domain directory needs its own `calibration.txt`, `selection.txt` and `holdout.txt`.

```bash
--mode specialized --domain technical-support --domain-corpus-dir data/support
```

Use `--mode hybrid` with the same files and, optionally, `--domain-weight 0.6` to change the weight used for ranking. Evaluate the selected model on the tasks that matter to your application. The domain name is a label, and the supplied data drives the selection.

The output directory contains `model.gguf`, `report.json`, candidate measurements and logs. A 5,000,000,000-byte budget is a **5 GB file ceiling**. Actual service VRAM also includes the KV cache and inference buffers. To request an exact file size with an existing calibration and baseline, use `benchmarks/select_precision.py` with `--budget-bytes N --exact-budget`. The chosen codecs and tensor alignment determine which sizes are reachable. [Exact sizing and validation](docs/REPRODUCTION.md#exact-size-and-failure-tests)

QuantBySkill source and documentation are available under [GPL-3.0-only](LICENSE). See [third-party notices and data provenance](THIRD_PARTY.md) and the [reference registry](research/bibliography/references.json).
