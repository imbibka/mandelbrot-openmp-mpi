#!/bin/bash
set -eu
cd "$(dirname "$0")"
c++ -O3 -std=c++17 -ffp-contract=off render.cpp -o sequential
if [[ "${1:-all}" == first ]]; then
  ./sequential seq 512 100 mandelbrot.ppm
  exit
fi
if [[ "$(uname)" == Darwin ]]; then
  omp="$(brew --prefix libomp)"
  /usr/bin/clang++ -O3 -std=c++17 -ffp-contract=off -Xpreprocessor -fopenmp -I"$omp/include" render.cpp -L"$omp/lib" -Wl,-rpath,"$omp/lib" -lomp -o threaded
else
  g++ -O3 -std=c++17 -ffp-contract=off -fopenmp render.cpp -o threaded
fi
mpicxx -O3 -std=c++17 -ffp-contract=off -DUSE_MPI render.cpp -o distributed
