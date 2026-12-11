# TensoTrim

[Français](README.fr.md) · [Scientific documentation](docs/SCIENCE.md) · [Reproduction guide](docs/REPRODUCTION.md)

**Adaptive GGUF compression with selective capability preservation.** TensoTrim searches for a quantized model within a file-size budget. Supply examples from a domain to prioritize capabilities the model already has, such as medical knowledge, technical reading or tool use. The compressor changes quantization and precision allocation without fine-tuning the original weights.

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

## Research evidence

- **Tool use.** A task-aware Qwen3-14B completed **191/192 MCP tasks**, up from **180/192** for its calibrated general-purpose reference at the same file size and VRAM.
- **Medical knowledge.** On a bilingual panel of 799 questions, Qwen3-14B gained **9.40 percentage points** at equal file size and VRAM with domain calibration and differential bit allocation.

These results used research recipes on specific panels. The public domain modes use corpus-guided calibration and mixed precision. The scientific documentation covers the task-specific allocations, subsequent tests, transfer failures and cases where lower VRAM coincided with fewer completed operations. [Methods, results and limits](docs/SCIENCE.md)

TensoTrim source and documentation are available under [GPL-3.0-only](LICENSE). See [third-party notices and data provenance](THIRD_PARTY.md) and the [reference registry](research/bibliography/references.json).
