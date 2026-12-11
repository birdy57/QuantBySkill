# Reproduce the CPU comparison

[Version française](REPRODUCTION.fr.md) · [Scientific documentation](SCIENCE.md)

This example compares the selected QuantBySkill GGUF and its calibrated native llama.cpp reference on the same held-out text. It checks all three modes using a small model and a **106,000,000-byte** ceiling. The example domain is a separate subset of WikiText-2 for testing the interface. An application-specific capability study needs an application corpus and independent functional tasks.

## Build and obtain the inputs

From the repository root on Linux x86-64, install Git, CMake 3.24+, Ninja, a C++20 compiler, OpenSSL 3 development headers, curl and [uv](https://docs.astral.sh/uv/). The example needs network access to the pinned upstream repositories and several GiB of disk space. Build artifacts, data and results are written under ignored directories.

```bash
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 4
scripts/build-tools.sh

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-demo.txt
uv venv --python 3.12 .venv-llama-convert
uv pip install --python .venv-llama-convert/bin/python \
  -r build/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt

scripts/prepare-smollm2.sh
```

The example verifies the [upstream files](../scripts/smollm2-inputs.sha256) and the converted BF16 GGUF by SHA-256. It generates six partitions and records their source row ranges and hashes. The general and example-domain samples use distinct rows for calibration, selection and holdout. The script also removes repeated lines of twelve or more words across these six partitions.

| Input | Pin |
| --- | --- |
| GGML compiled with QuantBySkill | `25eec6f32713886390debe9b03785aa82f015ce3` |
| llama.cpp CPU tools and HF converter | `4066b9d406ec1dd4f82809cd735f515adca607ce` |
| [SmolLM2-135M source](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` |
| [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) | `b08601e04326c79dfdd32d625aee71d232d685c3` |
| Converted BF16 GGUF, SHA-256 | `95a3ac4dda6eb8e0fa97c0bf61783051cccf337a23ffcaf1ea054a08d7019da5` |

For a local GGML checkout at its pinned revision, pass its path to CMake as `-DQUANTBYSKILL_LLAMA_SOURCE=/path/to/checkout`. For CUDA, build the comparison tools at the same llama.cpp revision with `GGML_CUDA=ON`, then pass their directory with `--bin` and choose the number of GPU layers with `--gpu-layers`. The release test below uses CPU inference.

## Run and read the comparison

```bash
ctest --test-dir build/native --output-on-failure
.venv/bin/python -m unittest discover -s benchmarks
scripts/verify-smollm2.sh results/smollm2-release
```

Choose a fresh result directory when repeating the benchmark. The script uses eight calibration windows and eight evaluation windows per split, each at context 128, and tests the native byte-targeted and Q4_K_M recipes plus QuantBySkill challengers. Set `QUANTBYSKILL_THREADS` to change the CPU thread count. Each JSON report records the requested and selected modes, the calibrated native reference, the final size, the held-out KL and perplexity, and the decision. A fallback to the calibrated native reference is a valid outcome. The final JSON printed by the script puts the selected and native measurements side by side.

The optional `--bench` flag on the compression command reports prefill, generation and host RSS using `llama-bench`. The per-call evaluation duration in the JSON report serves a different purpose. A byte ceiling limits serialized GGUF size. A VRAM target requires separate runtime measurements at the intended context and concurrency.

## Exact size and failure tests

The verification script also runs the advanced solver with an exact budget equal to the calibrated Q4_K_M baseline. This makes the byte target feasible. To reproduce that step separately after the universal run, use a fresh output filename.

```bash
run=results/smollm2-release/universal
model=models/smollm2-135m/smollm2-135m-bf16.gguf
baseline="$run/stock-q4_k_m.gguf"
budget=$(stat -c '%s' "$baseline")

.venv/bin/python benchmarks/select_precision.py "$run/weights.json" "$model" \
  "$run/imatrix.gguf" "$baseline" results/exact-example.gguf \
  --quantizer build/llama-cpu/bin/llama-quantize \
  --log results/exact-example.log --budget-bytes "$budget" --exact-budget
build/native/quantbyskill validate results/exact-example.gguf
```

This step verifies the GGUF metadata, tensor types and byte count. Quality claims on a new exact-size recipe require a separate held-out comparison. The reproduction script checks that the full compressor rejects a one-byte ceiling and returns a report without a published model.

## Release verification result

On the validation host (Intel Core i7-14700KF, Linux x86-64, CPU build, eight threads, context 128), all three modes selected the calibrated native byte-targeted recipe at **105,999,904 bytes**. Its general holdout KL was **0.025018** and perplexity **29.532406**. The domain holdout gave **KL 0.023717** and **perplexity 36.951644**. The general-purpose recipe was retained by all three modes on this example. The exact-size export matched **105,453,856 bytes** and the one-byte ceiling was rejected.
