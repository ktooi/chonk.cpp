#!/usr/bin/env bash
# Package a committed fork revision for Linux x86-64. Build on a CUDA toolkit
# host. No driver or GPU is needed when --cuda-archs is explicit.
set -euo pipefail
root=$(git -C "$(dirname -- "$0")" rev-parse --show-toplevel)
rev=$(git -C "$root" rev-parse --verify HEAD)
name="chonk-${rev}-linux-x64-cuda"
out="${1:-$root/dist}"
archs="${2:-86}"
[[ "$archs" =~ ^[0-9]+a?(-real)?(;[0-9]+a?(-real)?)*$ ]] || { echo "Invalid CUDA architectures" >&2; exit 2; }
mkdir -p -- "$out"
out=$(cd -- "$out" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/chonk-fork.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
stage="$work/$name"
mkdir -p "$stage/bin" "$work/source"
git -C "$root" archive "$rev" -- LICENSE chonk_launch.py scripts/probe_shared_experts.py scripts/build_linux_cuda.sh patches/chonk-v2.4.patch |
    tar -xf - -C "$work/source"
unset LLAMA_CPP_BASE_SHA LLAMA_CPP_REPO
CHONK_ENGINE_COMMIT="$rev" bash "$work/source/scripts/build_linux_cuda.sh" \
    --v2.4 --portable --cuda-archs "$archs" --bundle-cuda-libs \
    --cmake-arg "-DCMAKE_CUDA_FLAGS=--threads 1" -j "${BUILD_JOBS:-2}" \
    --src "$work/base" --build-dir "$work/build"
cp -L "$work/build/bin/llama-server" "$stage/bin/"
cp -a "$work/build/bin/"lib*.so* "$stage/bin/"
for lib in libggml-cuda libcudart libcublas libcublasLt; do
    compgen -G "$stage/bin/$lib.so*" >/dev/null || { echo "Missing $lib" >&2; exit 1; }
done
test -z "$(find "$stage/bin" -xtype l -print -quit)"
cp "$work/source/"{LICENSE,chonk_launch.py} "$stage/"
cp "$work/source/scripts/probe_shared_experts.py" "$stage/"
cp "$work/base/LICENSE" "$stage/LICENSE-llama.cpp.txt"
printf '%s\n' "$rev" > "$stage/REVISION"
tar -C "$work" -czf "$work/$name.tar.gz" "$name"
mv -- "$work/$name.tar.gz" "$out/"
cd -- "$out"
sha256sum "$name.tar.gz" | tee "$name.tar.gz.sha256"
