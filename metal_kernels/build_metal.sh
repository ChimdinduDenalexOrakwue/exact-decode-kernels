#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "[build_metal] Compiling shaders.metal -> shaders.air -> shaders.metallib..."
xcrun -sdk macosx metal -O2 -std=metal3.1 -c shaders.metal -o shaders.air
xcrun -sdk macosx metallib shaders.air -o shaders.metallib
rm -f shaders.air

echo "[build_metal] Compiling metal_runtime.mm -> libmetal_kernels.dylib..."
clang++ -std=c++20 -O3 -fobjc-arc -shared -fPIC \
    -framework Metal -framework Foundation \
    metal_runtime.mm -o libmetal_kernels.dylib

echo "[build_metal] Build complete:"
ls -lh shaders.metallib libmetal_kernels.dylib
