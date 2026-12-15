#pragma once
#include "moe.hpp"
#include <limits>

namespace twinroute {
// A queue borrows jobs and rows until finish. Failed submissions must drain
// their own partial work. finish() must drain even when it reports an error.
template<class Left, class Right>
std::vector<float> dispatch(const std::vector<unsigned>& owners, const std::vector<Pick>& top,
                            std::size_t width, Left& left, Right& right, bool overlap = true,
                            std::size_t picks_per_row = 0) {
    if (picks_per_row && top.size()%picks_per_row)
        throw std::invalid_argument("incomplete token group");
    const auto plan = route(owners, top);
    if (!width || top.size() > std::numeric_limits<std::size_t>::max() / width)
        throw std::invalid_argument("invalid row size");
    std::vector<float> rows(top.size() * width);
    static_assert(noexcept(left.submit(plan[0],rows.data(),width)) && noexcept(left.finish()) &&
                  noexcept(right.submit(plan[1],rows.data(),width)) && noexcept(right.finish()),
                  "queue operations must not throw");
    bool pending = false;
    bool ok = true;
    if (!plan[0].empty()) {
        ok = left.submit(plan[0],rows.data(),width);
        pending = ok && overlap;
        if (ok && !overlap) ok = left.finish();
    }
    if (ok && !plan[1].empty()) {
        ok = right.submit(plan[1],rows.data(),width) && right.finish();
    }
    if (pending && !left.finish()) ok = false;
    if (!ok) throw std::runtime_error("device queue failed");
    std::vector<float> out(width*(picks_per_row ? top.size()/picks_per_row : 1));
    for (std::size_t i = 0; i < top.size(); ++i)
        for (std::size_t j = 0; j < width; ++j)
            out[(picks_per_row ? i/picks_per_row : 0)*width+j] += top[i].weight * rows[i*width+j];
    return out;
}
}
