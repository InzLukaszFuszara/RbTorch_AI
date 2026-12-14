// SPDX-License-Identifier: GPL-3.0-only
#include <c10/core/Allocator.h>
#include <c10/util/ConstexprCrc.h>
#include <c10/util/safe_numerics.h>
#include <iostream>

int main() {
    c10::CachingAllocator::Stat stat;
    stat.increase(71);
    stat.decrease(19);
    stat.reset_peak();
    c10::CachingAllocator::DurationStat duration;
    for (auto n : {5, 2, 9}) duration.increase(n);
    uint64_t out = 0;
    bool overflow = c10::mul_overflows(UINT64_MAX, uint64_t{3}, &out);
    std::cout << stat.current << ' ' << stat.peak << ' ' << stat.allocated << ' ' << stat.freed
              << ' ' << duration.total << ' ' << duration.min << ' ' << duration.max << ' ' << duration.count
              << ' ' << overflow << ' ' << out << ' ' << c10::util::crc64("a\0b", 3).checksum() << '\n';
}
