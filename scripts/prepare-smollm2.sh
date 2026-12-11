#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
python_demo=${QUANTBYSKILL_PYTHON:-"$root/.venv/bin/python"}
python_convert=${QUANTBYSKILL_CONVERTER_PYTHON:-"$root/.venv-llama-convert/bin/python"}
converter="$root/build/llama.cpp/convert_hf_to_gguf.py"
model_dir=models/smollm2-135m
corpus_dir=corpora/wikitext-2-raw-v1
output="$model_dir/smollm2-135m-bf16.gguf"
model_url=https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2
corpus_url=https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1

download() {
    local url="$1" path="$2"
    if [[ ! -f "$path" ]]; then
        curl --fail --location --silent --show-error --retry 2 "$url" --output "$path.partial"
        mv -- "$path.partial" "$path"
    fi
}

mkdir -p "$model_dir/hf" "$corpus_dir"
for file in README.md config.json generation_config.json merges.txt model.safetensors \
            special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
    download "$model_url/$file?download=true" "$model_dir/hf/$file"
done
for partition in train validation test; do
    download "$corpus_url/$partition-00000-of-00001.parquet?download=true" "$corpus_dir/$partition.parquet"
done
sha256sum --check scripts/smollm2-inputs.sha256
if [[ ! -f "$output" ]]; then
    "$python_convert" "$converter" "$model_dir/hf" --outtype bf16 --outfile "$output.partial"
    mv -- "$output.partial" "$output"
fi
sha256sum --check - <<'EOF'
95a3ac4dda6eb8e0fa97c0bf61783051cccf337a23ffcaf1ea054a08d7019da5  models/smollm2-135m/smollm2-135m-bf16.gguf
EOF
chmod a-w -- "$model_dir/hf/model.safetensors" "$output"
"$python_demo" scripts/prepare_demo_partitions.py "$corpus_dir"
