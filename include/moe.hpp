#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace twinroute {
struct Pick { unsigned expert; float weight; };
struct Job { unsigned expert; std::size_t slot; };
using Plan = std::array<std::vector<Job>, 2>;

// One token, already normalized router weights. Each device writes a separate
// result row per selected expert. Restore router order before accumulation.
inline Plan route(const std::vector<unsigned>& owners, const std::vector<Pick>& top) {
    Plan plan;
    for (std::size_t i = 0; i < top.size(); ++i) {
        const auto p = top[i];
        if (p.expert >= owners.size() || owners[p.expert] > 1 || !std::isfinite(p.weight))
            throw std::invalid_argument("invalid expert, owner or weight");
        plan[owners[p.expert]].push_back({p.expert, i});
    }
    return plan;
}

template<class Compute>
std::vector<float> evaluate(const std::vector<unsigned>& owners, const std::vector<Pick>& top,
                            std::size_t width, Compute compute) {
    const auto plan = route(owners, top);
    std::vector<std::vector<float>> rows(top.size());
    for (unsigned d = 0; d < 2; ++d) {
        for (auto job : plan[d]) {
            rows[job.slot] = compute(d, job.expert);
            if (rows[job.slot].size() != width) throw std::invalid_argument("wrong output width");
        }
    }
    std::vector<float> result(width, 0);
    for (std::size_t i = 0; i < top.size(); ++i)
        for (std::size_t j = 0; j < width; ++j)
            result[j] += top[i].weight * rows[i][j];
    return result;
}
}
