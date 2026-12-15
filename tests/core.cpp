#include "slot.hpp"
#include "moe.hpp"
#include <string>
#include <random>
#include <algorithm>
using namespace twinroute;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while(0)
struct Mock {
    std::string log;
    bool fail = false;
    bool allocate(std::size_t) { log += 'a'; return !fail; }
    void wait() { log += 'w'; }
    void download(std::size_t) { log += 'd'; }
    void sync_source() { log += 's'; }
    void upload(std::size_t) { log += 'u'; }
    void record() { log += 'r'; }
};
int main() {
    Slot s{};
    Mock m;
    CHECK(!s.transfer(m,0,4) && !s.transfer(m,5,4) && m.log.empty());
    CHECK(s.transfer(m,4,4) && s.transfer(m,1,4));
    CHECK(!s.transfer(m,5,8)); // previous allocation still holds only four bytes
    s.drain(m);
    s.drain(m);
    CHECK(m.log=="adsurwdsurw" && s.copies==2);
    Slot f{};
    Mock bad;
    bad.fail=true;
    CHECK(!f.transfer(bad,1,4) && !f.transfer(bad,2,4) && bad.log=="a");
    std::mt19937 rng(42);
    std::vector<unsigned> owners(256), ids(256);
    for (unsigned i=0;i<256;++i) ids[i]=i;
    for (unsigned n=0;n<1000;++n) {
        for (auto& d:owners) d=n<2?n:rng()%2;
        std::shuffle(ids.begin(),ids.end(),rng);
        std::vector<Pick> picks;
        float ref=0;
        for(unsigned i=0;i<8;++i) {
            picks.push_back({ids[i],float(i+1)/36});
            ref+=picks.back().weight*ids[i];
        }
        auto out=evaluate(owners,picks,2,[&](unsigned d,unsigned id){
            CHECK(d==owners[id]);
            return std::vector<float>{float(id),-float(id)};
        });
        CHECK(std::abs(out[0]-ref)<0.0001f && out[1]==-out[0]);
    }
    try { route(owners,{{256,1}}); return 1; } catch(const std::invalid_argument&) {}
    try { evaluate({0},{{0,1}},1,[](unsigned,unsigned){return std::vector<float>{};}); return 1; }
    catch(const std::invalid_argument&) {}
}
