// tfq6_topk::select against std::sort on the CPU, ties and unused slots included. Part of `make test`.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <tuple>
#include "../src/converters/tfq6/tfq6_topk.hpp"

template<unsigned K> bool test() {
    std::mt19937 gen(271226);
    for (unsigned run = 0; run < 512; ++run) {
        float e[512];
        uint32_t s[512], m[512];
        std::array<std::tuple<float, uint32_t, uint32_t>, 512> ref;
        for (unsigned i = 0; i < 512; ++i) {
            bool pad = (run % 7 == 0 && i >= 64) || (run % 7 == 1 && i >= 256);
            e[i] = pad ? 1e30f : run == 2 ? float(i) : run == 3 ? float(511 - i) : float(gen() % (1 + run % 11));
            s[i] = pad ? UINT32_MAX : run == 0 ? 0 : gen() % 16;
            m[i] = pad ? UINT32_MAX : ((gen() % 128) << 16) | (i % 256);
            ref[i] = {e[i], s[i], m[i]};
        }
        std::sort(ref.begin(), ref.end());
        tfq6_topk::select<K>(e, s, m, 0);
        for (unsigned i = 0; i < K; ++i) {
            if (ref[i] != std::make_tuple(e[i], s[i], m[i])) {
                std::fprintf(stderr, "keep %u run %u rank %u differs\n", K, run, i);
                return false;
            }
        }
    }
    return true;
}

int main() {
    if (!test<64>() || !test<128>()) return 1;
    std::puts("tfq6_topk OK: 512 lists each at 64 and 128");
}
