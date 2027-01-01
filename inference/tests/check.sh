#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
make -C inference BUILD_DIR="$build" all
flags=(-std=c++17 -fopenmp -mavx2 -mfma)
g++ "${flags[@]}" -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie inference/tests/nhwc.cpp -o "$build/sanitized"
OMP_NUM_THREADS=2 "$build/sanitized"
if grep -qw avx_vnni /proc/cpuinfo; then
    g++ "${flags[@]}" -O3 -mavxvnni inference/tests/nhwc.cpp -o "$build/native"
    for threads in 1 2; do
        OMP_NUM_THREADS=$threads "$build/native"
    done
elif [[ ${1:-} == --accuracy ]]; then
    echo "Full accuracy requires AVX-VNNI" >&2
    exit 1
else
    echo "AVX-VNNI unavailable, ran AVX2 tests only"
fi

if [[ ${1:-} == --accuracy ]]; then
    unset QUICK_TEST
    OMP_NUM_THREADS=2 "$build/ternary_infer" export/ternary_resnet18.bin \
        export/static_scales.json export/cifar10_test.bin 5 20 | tee "$build/results"
    awk -F '[ /]+' '/^Overall: / && $3 == 10000 && $2 >= 9446 { ok=1 } END { exit !ok }' "$build/results"
fi
