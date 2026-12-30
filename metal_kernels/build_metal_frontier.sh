#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "[build_metal_frontier] Compiling shaders_frontier.metal -> shaders_frontier.air -> shaders_frontier.metallib..."
xcrun -sdk macosx metal -O2 -std=metal3.1 -c shaders_frontier.metal -o shaders_frontier.air
xcrun -sdk macosx metallib shaders_frontier.air -o shaders_frontier.metallib
rm -f shaders_frontier.air

echo "[build_metal_frontier] Compiling metal_frontier_runtime.mm -> libmetal_frontier_kernels.dylib..."
clang++ -std=c++20 -O3 -fobjc-arc -shared -fPIC \
    -framework Metal -framework Foundation \
    metal_frontier_runtime.mm -o libmetal_frontier_kernels.dylib

echo "[build_metal_frontier] Build complete:"
ls -lh shaders_frontier.metallib libmetal_frontier_kernels.dylib
