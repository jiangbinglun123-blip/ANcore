#include "router.hpp"
#include <limits>
#include <random>
using namespace twinroute;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while(0)

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> sample(-1,1);
    for (int width: {1,15,16,17,31,32,2048}) {
        std::vector<float> x(width,1), gate(257*width,0);
        auto tied=route_token(gate.data(),x.data(),width,1);
        for (unsigned i=0;i<8;++i) CHECK(tied[i].expert==i && tied[i].weight==0.125f);
        CHECK(tied[8].expert==256 && tied[8].weight==.5f);
        CHECK(shared_owner(tied,3)==0 && shared_owner(tied,4)==1);
        for (auto& f:gate) f=sample(rng);
        for (auto& f:x) f=sample(rng);
        auto a=route_token(gate.data(),x.data(),width,1.5f,false);
        auto b=route_token(gate.data(),x.data(),width,1.5f);
        float sum=0;
        for (unsigned i=0;i<9;++i) {
            CHECK(a[i].expert==b[i].expert && std::abs(a[i].weight-b[i].weight)<1e-6f);
            if (i<8) sum+=b[i].weight;
        }
        CHECK(std::abs(sum-1.5f)<1e-6f);
        x[0]=std::numeric_limits<float>::infinity();
        try { route_token(gate.data(),x.data(),width,1); return 1; }
        catch(const std::invalid_argument&) {}
    }
}
