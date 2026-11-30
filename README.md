# OpenMP Scheduling for Irregular Workloads — Mandelbrot Set Generation

How much work does a thread receive when every thread is assigned the same number of pixels? In our Mandelbrot renderer, two threads with equal-sized partitions performed 2.64 million and 87.69 million iterations respectively. This project examines how that imbalance affects rendering time and how well different scheduling strategies distribute the work.

**SDU University · Parallel and Distributed Computing · Group 103**

**Team:** Arystanbek Bibinur, Serik Aliya, and Zholdybayeva Aisha

[Research paper (PDF)](report/Mandelbrot_Group103.pdf) · [Benchmark results](data/summary.csv) · [Thread workload measurements](data/workers.csv)

## The Mandelbrot set

Each pixel represents a complex coordinate $c$. Starting from $z_0 = 0$, the renderer repeatedly evaluates

$$z_{n+1} = z_n^2 + c.$$

If $|z_n| > 2$, the point escapes and the renderer records how many iterations it took. If the point reaches the iteration limit, the renderer colours it black. Because the number of iterations varies from pixel to pixel, equally sized image regions can require very different amounts of computation.

## Implementations

| Mode | How the work is distributed |
|---|---|
| Sequential | One thread computes every pixel. Its elapsed time provides the baseline for the same image and iteration limit. |
| OpenMP static | Threads receive predetermined portions of a shared pixel array. |
| OpenMP dynamic | A thread receives another chunk when it finishes its current chunk. |
| OpenMP guided | Threads receive progressively smaller chunks as the remaining work decreases. |
| MPI send/receive | Each process computes a contiguous pixel range. Rank 0 computes its own range and receives the other results through explicit messages. |
| MPI gather | Processes use the same partitioning and assemble the output on rank 0 with `MPI_Gatherv`. |

A separate MPI experiment uses one coordinator and three workers to compare jobs containing 1, 8, or 32 image rows.

## Experimental setup

- **Hardware:** MacBook Air with Apple M1 and 8 GB RAM, running macOS.
- **Software:** C++17, OpenMP, MPI, and Python 3 for benchmarking and plotting.
- **Main benchmark:** 1024 × 1024 pixels with iteration limits of 100, 1,000, 10,000, and 100,000.
- **Parallel configurations:** 1, 2, 4, and 8 OpenMP threads or MPI processes. All MPI processes ran on the same laptop.
- **Resolution experiment:** 512 × 512, 1024 × 1024, and 2048 × 2048 pixels at an iteration limit of 1,000.
- **Measurement:** Three runs per configuration. The main benchmark and resolution experiment produced 288 timings across 96 configurations. The MPI block-size experiment produced nine additional timings.
- **Correctness:** The benchmark compares checksums of the pixel iteration counts across implementations for each input.

We report mean execution time, speedup relative to the sequential baseline, and parallel efficiency. Timing includes computation and MPI result collection. Image export and checksum calculation take place after the timer stops.

## Results

Fastest observed configuration at each iteration limit for a 1024 × 1024 image:

| Iteration limit | Fastest configuration | Sequential time | Parallel time | Speedup |
|---:|---|---:|---:|---:|
| 100 | OpenMP guided, 4 threads | 0.0643 s | 0.0202 s | 3.18× |
| 1,000 | OpenMP guided, 8 threads | 0.6891 s | 0.1314 s | 5.24× |
| 10,000 | OpenMP dynamic, 8 threads | 6.061 s | 1.072 s | 5.65× |
| 100,000 | OpenMP dynamic, 8 threads | 60.145 s | 10.337 s | 5.82× |

At an iteration limit of 1,000, static scheduling assigned exactly 262,144 pixels to each of four threads. The two middle partitions required about 33 times as many iterations as the outer partitions. Dynamic scheduling produced the most even iteration counts in the diagnostic run, while guided scheduling recorded the shortest mean time at four threads for that input.

In the separate MPI experiment, blocks of 8 rows had the lowest mean time: 219.0 ms, compared with 224.7 ms for 1 row and 228.9 ms for 32 rows. The individual measurements overlapped across block sizes.

## Build and run

On macOS, the build uses the Apple C++ compiler, Homebrew `libomp`, and Open MPI. From the repository root:

```bash
brew install libomp open-mpi
bash build.sh
```

Example runs for the same 1024 × 1024 image and iteration limit of 1,000:

```bash
./sequential seq 1024 1000
OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_SCHEDULE=guided ./threaded omp 1024 1000
mpirun -np 4 ./distributed gather 1024 1000
```

For a quick check of all six modes, run `python3 experiment.py demo`. To reproduce the final series, run these commands in order:

```bash
python3 experiment.py study
python3 finish.py --limits 10000 100000
```

The second command reuses completed measurements from the first series, runs the additional experiments, and generates CSV files, SVG figures, and a local `charts.html` report.

### macOS compiler note

If Apple Clang reports `'algorithm' file not found`, use the C++ header directory from the selected SDK when building:

```bash
sdk="$(xcrun --sdk macosx --show-sdk-path)"
header="$(find -L "$sdk/usr/include" "$(xcode-select -p)/usr/include" \
  -type f -path '*/c++/v1/algorithm' -print 2>/dev/null | head -n 1)"
```

If `header` contains a path, run:

```bash
CPLUS_INCLUDE_PATH="$(dirname "$header")${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}" \
  SDKROOT="$sdk" bash build.sh
```

## Files

| Path | Contents |
|---|---|
| `render.cpp` | Mandelbrot calculation and the six main execution modes |
| `profile.cpp` | Per-thread pixel and iteration counters |
| `blocks.cpp` | Dynamic MPI row-block experiment |
| `build.sh` | Build commands for the sequential, OpenMP, and MPI executables |
| `experiment.py`, `finish.py`, `graphs.py` | Benchmark execution, result summaries, and figures |
| `data/` | Raw timings, summary statistics, thread workloads, and MPI block measurements |
| `report/Mandelbrot_Group103.pdf` | Research paper with methods, figures, and conclusions |
