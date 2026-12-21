#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
nvcc -std=c++17 -O3 -arch=sm_70 -Xcompiler=-fPIC,-fopenmp,-march=native \
    -shared kernel.cu transfer.cpp -lcublas -o libflow.so
