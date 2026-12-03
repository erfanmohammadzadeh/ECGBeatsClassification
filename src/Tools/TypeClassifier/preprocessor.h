#ifndef PREPROCESSOR_H
#define PREPROCESSOR_H
#include <array>
#include <vector>

class Preprocessor
{
public:
    Preprocessor();
    static constexpr int   STM32_FS      = 178;
    static constexpr int   MITBIH_FS     = 360;
    static constexpr int   WINDOW_MITBIH = 360;
    static constexpr int   N_LEADS       = 3;      // Lead II, Lead V1
    static constexpr float ADC_BASELINE  = 0;

    // One window: window[lead][sample]; lead 0 = Lead II, lead 1 = Lead V1.
    using Window = std::array<std::array<float, WINDOW_MITBIH>, N_LEADS>;

    // leads[0] = Lead II, leads[1] = Lead V1, same length.
    // Resamples 178 Hz -> 360 Hz and z-scores each lead per window, then
    // returns windows of WINDOW_MITBIH samples (50 % overlap).
    static std::vector<Window>
    process(const std::array<std::vector<float>, N_LEADS>& leads);

};

#endif // PREPROCESSOR_H
