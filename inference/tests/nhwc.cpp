#include <immintrin.h>
#include <numeric>
#include <random>

#ifndef __AVXVNNI__
// Test-only substitute for runners without AVX-VNNI. With ternary weights
// each pair sums to at most 510 in magnitude, so maddubs cannot saturate.
static __m256i ternary_dot(__m256i acc, __m256i x, __m256i w) {
    auto pairs = _mm256_maddubs_epi16(x, w);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
}
#undef _mm256_dpbusd_epi32
#define _mm256_dpbusd_epi32 ternary_dot
#endif
#include "../src/engine.h"

static bool check(int pixels, int taps) {
    constexpr int C = 64, OC = 32;
    std::mt19937 rng(42);
    std::vector<uint8_t> input(pixels * C), residual(pixels * OC);
    std::vector<float> shortcut(pixels * OC);
    for (auto& x : input) x = rng() % 256;
    for (auto& x : residual) x = rng() % 256;
    for (auto& x : shortcut) x = int(rng() % 256) - 128;

    std::vector<int8_t> weights(OC * taps * C), packed(weights.size());
    for (auto& w : weights) w = int(rng() % 3) - 1;
    int k = 0;
    for (int block = 0; block < OC; block += 16)
        for (int i = 0; i < taps * C; i += 4)
            for (int lane = 0; lane < 16; ++lane)
                for (int j = 0; j < 4; ++j)
                    packed[k++] = weights[(block + lane) * taps * C + i + j];

    std::vector<const uint8_t*> ind;
    for (int tile = 0; tile < pixels; tile += 6)
        for (int t = 0; t < taps; ++t)
            for (int lane = 0; lane < 6; ++lane) {
                int p = std::min(tile + lane, pixels - 1);
                ind.push_back(input.data() + ((p + t) % pixels) * C);
            }

    float scale[OC], bias[OC];
    for (int o = 0; o < OC; ++o) {
        scale[o] = (o % 4 + 1) / 32.f;
        bias[o] = o - 10.f;
    }
    // Float, ReLU, ReLU with byte residual, ReLU with float shortcut.
    for (int test = 0; test < 4; ++test) {
        std::vector<float> raw(pixels * OC, NAN);
        std::vector<uint8_t> quant(pixels * OC, 127);
        #pragma omp parallel
        {
            conv_nhwc_indirect(ind.data(), pixels, taps, C, OC, packed.data(),
                scale, bias, std::min(test, 2), 2.f, quant.data(), raw.data(),
                test == 2 ? residual.data() : nullptr, .5f,
                test == 3 ? shortcut.data() : nullptr);
        }
        for (int p = 0; p < pixels; ++p)
            for (int o = 0; o < OC; ++o) {
                int sum = 0;
                for (int t = 0; t < taps; ++t)
                    for (int c = 0; c < C; ++c)
                        sum += input[((p + t) % pixels) * C + c] * weights[(o * taps + t) * C + c];
                int i = p * OC + o;
                float expected = sum * scale[o] + bias[o];
                if (test == 2) expected += residual[i] * .5f;
                if (test == 3) expected += shortcut[i];
                if (test) expected = std::clamp(std::nearbyint(expected * 2), 0.f, 255.f);
                float actual = test ? quant[i] : raw[i];
                if (actual != expected) {
                    fprintf(stderr, "pixels=%d taps=%d test=%d p=%d o=%d expected=%g got=%g\n",
                            pixels, taps, test, p, o, expected, actual);
                    return false;
                }
            }
    }
    return true;
}

int main() {
    for (int taps : {1, 9})
        for (int pixels = 6; pixels <= 11; ++pixels)
            if (!check(pixels, taps)) return 1;
    puts("NHWC kernel matches scalar reference");
}
