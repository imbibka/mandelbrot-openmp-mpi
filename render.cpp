#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

// A flat index maps to one pixel in the square image.
int escape_steps(int i, int side, int limit) {
    const double x = -2.0 + 3.0 * (i % side) / (side - 1);
    const double y = -1.5 + 3.0 * (i / side) / (side - 1);
    double real = 0, imag = 0;
    int steps = 0;
    while (steps < limit && real * real + imag * imag <= 4.0) {
        double next_real = real * real - imag * imag + x;
        imag = 2.0 * real * imag + y;
        real = next_real;
        ++steps;
    }
    return steps;
}

int main(int argc, char** argv) {
    if (argc < 4 || argc > 5) {
        std::cerr << "Usage: executable mode side limit [image.ppm]\n";
        return 2;
    }
    std::string mode = argv[1];
    int side = std::stoi(argv[2]), limit = std::stoi(argv[3]);
    if (side < 2 || side > 8192 || limit < 1) return 2;
    int rank = 0, p = 1;
    int total = side * side;
    std::vector<int> image;
#ifdef USE_MPI
    if (mode != "gather" && mode != "sendrecv") return 2;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    std::vector<int> counts(p), offsets(p);
    for (int r = 0; r < p; ++r) {
        counts[r] = total / p + (r < total % p);
        offsets[r] = (r == 0 ? 0 : offsets[r-1] + counts[r-1]);
    }
    std::vector<int> local(counts[rank]);
    if (rank == 0) image.resize(total);
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    for (int j = 0; j < counts[rank]; ++j)
        local[j] = escape_steps(offsets[rank] + j, side, limit);
    if (mode == "gather") {
        MPI_Gatherv(local.data(), counts[rank], MPI_INT, image.data(), counts.data(),
                    offsets.data(), MPI_INT, 0, MPI_COMM_WORLD);
    } else if (rank == 0) {
        std::copy(local.begin(), local.end(), image.begin());
        for (int r = 1; r < p; ++r)
            MPI_Recv(image.data() + offsets[r], counts[r], MPI_INT, r, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    } else {
        MPI_Send(local.data(), counts[rank], MPI_INT, 0, 0, MPI_COMM_WORLD);
    }
    double elapsed = MPI_Wtime() - start;
    MPI_Finalize();
#else
    image.resize(total);
    auto start = std::chrono::steady_clock::now();
#ifdef _OPENMP
    if (mode != "omp") return 2;
    #pragma omp parallel
    {
        #pragma omp single
        p = omp_get_num_threads();
        #pragma omp for schedule(runtime)
        for (int i = 0; i < total; ++i) image[i] = escape_steps(i, side, limit);
    }
#else
    if (mode != "seq") return 2;
    for (int i = 0; i < total; ++i) image[i] = escape_steps(i, side, limit);
#endif
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
#endif
    if (rank == 0) {
        uint64_t hash = 14695981039346656037ULL;
        for (int value : image) hash = (hash ^ uint64_t(value)) * 1099511628211ULL;
        std::cout << "mode=" << mode << " p=" << p << " seconds=" << std::setprecision(9)
                  << elapsed << " checksum=" << hash << '\n';
        if (argc == 5) {
            std::ofstream out(argv[4], std::ios::binary);
            out << "P6\n" << side << ' ' << side << "\n255\n";
            for (int v : image) {
                unsigned char rgb[3] = {};
                if (v < limit) {
                    rgb[0] = (v * 7ULL) % 256;
                    rgb[1] = (50 + v * 13ULL) % 256;
                    rgb[2] = (115 + v * 5ULL) % 256;
                }
                out.write(reinterpret_cast<const char*>(rgb), 3);
            }
            if (!out) return 1;
        }
    }
}
