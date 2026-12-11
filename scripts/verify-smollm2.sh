#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=$(realpath -m "${1:-"$root/results/smollm2-release"}")
python_demo=${QUANTBYSKILL_PYTHON:-"$root/.venv/bin/python"}
threads=${QUANTBYSKILL_THREADS:-4}
cd "$root"
bin="$root/build/llama-cpu/bin"
quantbyskill="$root/build/native/quantbyskill"
model="$root/models/smollm2-135m/smollm2-135m-bf16.gguf"
corpus="$root/corpora/wikitext-2-raw-v1/quantbyskill-demo"
budget=106000000

mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
common=(
    --calibration "$corpus/general/calibration.txt"
    --selection "$corpus/general/selection.txt"
    --holdout "$corpus/general/holdout.txt"
    --bin "$bin" --quantbyskill "$quantbyskill" --context 128
    --calibration-windows 8 --windows 8 --threads "$threads" --presets Q4_K_M
)
for mode in universal specialized hybrid; do
    options=(--mode "$mode")
    if [[ "$mode" != universal ]]; then
        options+=(--domain example --domain-corpus-dir "$corpus/domain")
    fi
    "$python_demo" benchmarks/compress_llm.py "$model" "$out/$mode" \
        --max-bytes "$budget" "${common[@]}" "${options[@]}"
    "$quantbyskill" validate "$out/$mode/model.gguf" > "$out/$mode/release-validate.json"
done

universal="$out/universal"
baseline="$universal/stock-q4_k_m.gguf"
# The baseline itself proves this exact byte budget is reachable.
exact=$(stat -c '%s' "$baseline")
"$python_demo" benchmarks/select_precision.py "$universal/weights.json" "$model" \
    "$universal/imatrix.gguf" "$baseline" "$out/exact.gguf" \
    --quantizer "$bin/llama-quantize" --log "$out/exact-export.log" \
    --budget-bytes "$exact" --exact-budget --threads "$threads" > "$out/exact-plan.json"
"$quantbyskill" validate "$out/exact.gguf" > "$out/exact-validate.json"

if "$python_demo" benchmarks/compress_llm.py "$model" "$out/impossible" \
        --max-bytes 1 "${common[@]}" > "$out/impossible.log" 2>&1; then
    echo "An impossible ceiling unexpectedly succeeded" >&2
    exit 1
fi
"$python_demo" scripts/verify_demo_outputs.py "$out" "$budget" "$exact"
