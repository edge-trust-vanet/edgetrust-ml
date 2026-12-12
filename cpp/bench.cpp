#include "edgetrust_models.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
int main(int argc, char** argv) {
    const char* model = argv[1];
    FILE* f = std::fopen(argv[2], "rb");
    int n = 0; if (std::fread(&n, sizeof(int), 1, f) != 1) return 1;
    std::vector<double> raw(n * EDGETRUST_N_FEATURES), out(n);
    if (std::fread(raw.data(), sizeof(double), raw.size(), f) != raw.size()) return 1;
    std::fclose(f);
    double (*fn)(const double*) = !std::strcmp(model, "lr") ? lr_predict : !std::strcmp(model, "dt") ? dt_predict :
                                  !std::strcmp(model, "ada") ? ada_predict : rf_predict;
    double x[EDGETRUST_N_FEATURES];
    for (int i = 0; i < n; ++i) { et_scale(&raw[i * EDGETRUST_N_FEATURES], x); out[i] = fn(x); }  // warm-up + output
    const int reps = 5;
    auto t0 = std::chrono::steady_clock::now();
    volatile double sink = 0;
    for (int r = 0; r < reps; ++r)
        for (int i = 0; i < n; ++i) { et_scale(&raw[i * EDGETRUST_N_FEATURES], x); sink += fn(x); }
    auto t1 = std::chrono::steady_clock::now();
    double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / (double(n) * reps);
    std::printf("%.3f\n", ns);
    FILE* o = std::fopen(argv[3], "wb"); std::fwrite(out.data(), sizeof(double), n, o); std::fclose(o);
    return 0;
}
