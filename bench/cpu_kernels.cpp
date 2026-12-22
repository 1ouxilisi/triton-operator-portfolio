// CPU 对照算子实现（OpenMP 多线程），用于量化内存带宽上限与基线性能。
// 编译: g++ -O3 -march=native -fopenmp -std=c++17 cpu_kernels.cpp -o cpu_kernels
// 运行: OMP_NUM_THREADS=4 ./cpu_kernels ../results/cpp_cpu_bench.json
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include <omp.h>

using Clock = std::chrono::steady_clock;

static double median_ms(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Result { std::string op; long long elems; double median_ms, min_ms, gbps; };

static Result bench(const std::string& op, long long elems, double bytes_per_elem,
                    std::function<void(int)> run, int warmup = 3, int iters = 15) {
    for (int i = 0; i < warmup; ++i) run(i);
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        run(i);
        auto t1 = Clock::now();
        ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    double med = median_ms(ts), mn = *std::min_element(ts.begin(), ts.end());
    double gbps = (double)elems * bytes_per_elem / (med * 1e6);
    Result r{op, elems, med, mn, gbps};
    printf("%-10s elems=%lld  median=%.3f ms  min=%.3f ms  eff_bw=%.1f GB/s\n",
           op.c_str(), elems, med, mn, gbps);
    return r;
}

int main(int argc, char** argv) {
    const int R = 4096, C = 4096;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> x((size_t)R * C), w(C), y((size_t)R * C), up((size_t)R * C);
    for (auto& v : x) v = dist(rng);
    for (auto& v : w) v = dist(rng);
    for (auto& v : up) v = dist(rng);
    int nthreads = omp_get_max_threads();
    printf("OpenMP threads = %d\n", nthreads);
    std::vector<Result> rs;

    // RMSNorm row-wise
    rs.push_back(bench("rmsnorm", (long long)R * C, 8.0, [&](int) {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < R; ++r) {
            const float* xr = &x[(size_t)r * C];
            float* yr = &y[(size_t)r * C];
            float ss = 0.f;
            #pragma omp simd reduction(+ : ss)
            for (int c = 0; c < C; ++c) ss += xr[c] * xr[c];
            float rstd = 1.f / std::sqrt(ss / C + 1e-6f);
            #pragma omp simd
            for (int c = 0; c < C; ++c) yr[c] = xr[c] * rstd * w[c];
        }
    }));

    // Softmax row-wise (max + exp + sum + normalize)
    rs.push_back(bench("softmax", (long long)R * C, 8.0, [&](int) {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < R; ++r) {
            const float* xr = &x[(size_t)r * C];
            float* yr = &y[(size_t)r * C];
            float m = -1e30f;
            #pragma omp simd reduction(max : m)
            for (int c = 0; c < C; ++c) m = std::max(m, xr[c]);
            float s = 0.f;
            #pragma omp simd reduction(+ : s)
            for (int c = 0; c < C; ++c) { float e = std::exp(xr[c] - m); yr[c] = e; s += e; }
            float inv = 1.f / s;
            #pragma omp simd
            for (int c = 0; c < C; ++c) yr[c] *= inv;
        }
    }));

    // SwiGLU: silu(gate) * up
    rs.push_back(bench("swiglu", (long long)R * C, 12.0, [&](int) {
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < (long long)R * C; ++i) {
            float g = x[i];
            float silu = g / (1.f + std::exp(-g));
            y[i] = silu * up[i];
        }
    }));

    // write JSON
    const char* out_path = argc > 1 ? argv[1] : "results/cpp_cpu_bench.json";
    FILE* f = fopen(out_path, "w");
    fprintf(f, "{\n  \"threads\": %d,\n  \"compiler\": \"g++ -O3 -march=native -fopenmp\",\n  \"cases\": [\n", nthreads);
    for (size_t i = 0; i < rs.size(); ++i) {
        auto& r = rs[i];
        fprintf(f, "    {\"op\": \"%s\", \"elems\": %lld, \"median_ms\": %.3f, \"min_ms\": %.3f, \"eff_gbps\": %.1f}%s\n",
                r.op.c_str(), r.elems, r.median_ms, r.min_ms, r.gbps, i + 1 < rs.size() ? "," : "");
    }
    fprintf(f, "  ]\n}\n");
    fclose(f);
    return 0;
}