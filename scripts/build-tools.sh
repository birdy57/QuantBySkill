#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source_dir="$root/build/llama.cpp"
build_dir="$root/build/llama-cpu"
revision=4066b9d406ec1dd4f82809cd735f515adca607ce
repository=https://github.com/ggml-org/llama.cpp.git

mkdir -p "$root/build"
if [[ ! -e "$source_dir" ]]; then
    git init "$source_dir"
    git -C "$source_dir" remote add origin "$repository"
fi
# Git can walk up to the QuantBySkill checkout if the tools directory has no repository.
if [[ "$(git -C "$source_dir" rev-parse --show-toplevel)" != "$source_dir" ]]; then
    echo "Expected a dedicated llama.cpp checkout at $source_dir" >&2
    exit 1
fi
if ! git -C "$source_dir" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$source_dir" fetch --depth 1 "$repository" "$revision"
    git -C "$source_dir" checkout --detach "$revision"
fi
if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$revision" ||
      -n "$(git -C "$source_dir" status --porcelain --untracked-files=no)" ]]; then
    echo "Expected a clean llama.cpp checkout at $revision in $source_dir" >&2
    exit 1
fi
cmake -S "$source_dir" -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_CCACHE=OFF -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$build_dir" --target llama-imatrix llama-quantize llama-perplexity llama-bench \
    --parallel "${QUANTBYSKILL_JOBS:-4}"
