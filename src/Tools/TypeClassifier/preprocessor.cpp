#include "preprocessor.h"
#include <algorithm>
#include <cmath>

Preprocessor::Preprocessor() {}

// Linear interpolation resampling (adequate for ECG here;
// replace with libsamplerate if you need exact FFT polyphase).
static std::vector<float> resampleLinear(const std::vector<float>& in,
                                         int outSize) {
    std::vector<float> out(outSize);
    if (in.empty() || outSize <= 0) return out;
    if (in.size() == 1) {
        std::fill(out.begin(), out.end(), in[0]);
        return out;
    }
    if (outSize == 1) {
        out[0] = in[0];
        return out;
    }
    const double ratio = double(in.size() - 1) / double(outSize - 1);
    for (int i = 0; i < outSize; ++i) {
        double pos = i * ratio;
        int    i0  = int(std::floor(pos));
        int    i1  = std::min(i0 + 1, int(in.size()) - 1);
        double t   = pos - i0;
        out[i] = float((1.0 - t) * in[i0] + t * in[i1]);
    }
    return out;
}



std::vector<Preprocessor::Window>
Preprocessor::process(const std::array<std::vector<float>, N_LEADS>& leads) {
    const size_t n = leads[0].size();
    if (n == 0) return {};
    for (int l = 1; l < N_LEADS; ++l)
        if (leads[l].size() != n) return {};

    // 178 Hz -> 360 Hz, duration preserved.
    const int n360 = int(double(n) * double(MITBIH_FS) / double(STM32_FS));
    if (n360 < WINDOW_MITBIH) return {};

    std::array<std::vector<float>, N_LEADS> s360;
    for (int l = 0; l < N_LEADS; ++l) {
        std::vector<float> centered(n);
        for (size_t i = 0; i < n; ++i)
            centered[i] = leads[l][i] - ADC_BASELINE;
        s360[l] = resampleLinear(centered, n360);
    }

    // Window with 50 % overlap; normalise each lead of each window separately.
    const int step = WINDOW_MITBIH / 2;
    std::vector<Window> windows;
    for (int i = 0; i + WINDOW_MITBIH <= n360; i += step) {
        Window w{};
        for (int l = 0; l < N_LEADS; ++l) {
            double mean = 0.0;
            for (int k = 0; k < WINDOW_MITBIH; ++k) {
                w[l][k] = s360[l][i + k];
                mean += w[l][k];
            }
            mean /= WINDOW_MITBIH;

            double sq = 0.0;
            for (int k = 0; k < WINDOW_MITBIH; ++k) {
                const double d = w[l][k] - mean;
                sq += d * d;
            }
            const double stddev = std::sqrt(sq / WINDOW_MITBIH) + 1e-8;
            for (int k = 0; k < WINDOW_MITBIH; ++k)
                w[l][k] = float((w[l][k] - mean) / stddev);
        }
        windows.push_back(w);
    }
    return windows;
}
