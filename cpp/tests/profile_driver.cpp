// Standalone driver for native profilers (gprof, perf, VTune, Valgrind/Callgrind).
//
// Runs cf_extract_image on real pre-processed images dumped by dump_images.py,
// so C++ hotspots can be profiled without Python in the way.
//
//   python cpp/tests/dump_images.py --images 4          -> cpp/build/profile_input/*.bin
//   gprof:  g++ -O2 -pg -fno-inline -fopenmp -Icpp/include cpp/tests/profile_driver.cpp \
//               cpp/src/cricket_features.cpp -o cpp/build/profile_driver
//           cpp/build/profile_driver cpp/build/profile_input 3 1   (dir, repeats, threads)
//           gprof cpp/build/profile_driver gmon.out > results/profiles/gprof_cpp.txt
//   perf:   perf record -g cpp/build/profile_driver cpp/build/profile_input 3 4 && perf report
//   VTune:  vtune -collect hotspots -- cpp\build\profile_driver.exe cpp\build\profile_input 3 8
#include "cricket_features.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static bool read_doubles(const std::string& path, std::vector<double>& v, std::size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    v.resize(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(double)));
    return static_cast<std::size_t>(f.gcount()) == n * sizeof(double);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <input_dir> [repeats=3] [threads=1]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 3;
    const int threads = argc > 3 ? std::atoi(argv[3]) : 1;
    int h = 0, w = 0, n = 0;
    {
        std::ifstream meta(dir + "/meta.txt");
        if (!(meta >> h >> w >> n)) { std::fprintf(stderr, "cannot read %s/meta.txt\n", dir.c_str()); return 2; }
    }
    std::vector<std::vector<double>> grays(n), rgbs(n);
    for (int i = 0; i < n; ++i) {
        if (!read_doubles(dir + "/gray_" + std::to_string(i) + ".bin", grays[i], std::size_t(h) * w) ||
            !read_doubles(dir + "/rgb_" + std::to_string(i) + ".bin", rgbs[i], std::size_t(h) * w * 3)) {
            std::fprintf(stderr, "cannot read image %d\n", i);
            return 2;
        }
    }
    const int grid = 8, width = cf_core_width();
    std::vector<double> out(std::size_t(grid) * grid * width);
    double checksum = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < repeats; ++r)
        for (int i = 0; i < n; ++i) {
            if (cf_extract_image(grays[i].data(), rgbs[i].data(), h, w, grid, out.data(), threads) != 0) return 1;
            checksum += out[0];
        }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s | %d image(s) x %d repeats, %d thread(s): %.1f ms/image (checksum %.6f)\n",
                cf_version(), n, repeats, threads, ms / (n * repeats), checksum);
    return 0;
}
