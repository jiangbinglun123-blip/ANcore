#include "router.hpp"

struct Token {
    std::vector<float> x = std::vector<float>(D);
    std::vector<float> ref = std::vector<float>(D);
    std::vector<Pick> top;
};

static double us_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
}

static void run_resident() {
    unsigned n;
    float scale;
    read_bytes(&n,4);
    read_bytes(&scale,4);
    if (!n || n>1024) throw std::runtime_error("invalid token count");
    std::vector<float> gate(257*D);
    read_bytes(gate.data(),gate.size()*4);
    std::vector<Token> tokens(n);
    std::vector<double> routing, scalar;
    for (auto& t:tokens) {
        read_bytes(t.x.data(),D*4);
        unsigned ids[8];
        read_bytes(ids,sizeof(ids));
        read_bytes(t.ref.data(),D*4);
        std::vector<Pick> baseline;
        const bool reversed=routing.size()%2;
        for (bool vectorize:{reversed,!reversed}) {
            auto start=std::chrono::steady_clock::now();
            auto top=route_token(gate.data(),t.x.data(),D,scale,vectorize);
            double us=us_since(start);
            (vectorize ? routing : scalar).push_back(us);
            (vectorize ? t.top : baseline)=std::move(top);
        }
        for (int i=0;i<9;++i)
            if (t.top[i].expert!=baseline[i].expert || std::abs(t.top[i].weight-baseline[i].weight)>1e-6)
                throw std::runtime_error("scalar route disagreement");
        for (int i=0;i<8;++i)
            if (t.top[i].expert!=ids[i]) throw std::runtime_error("router disagreement");
    }
    std::sort(routing.begin(),routing.end());
    std::sort(scalar.begin(),scalar.end());
    std::printf("tokens=%u CPU router scalar/default p50=%.1f/%.1f us\n",n,scalar[(n-1)/2],routing[(n-1)/2]);
    std::vector<float> w;
    std::array<int,258> offsets{};
    unsigned mode;
    read_bytes(&mode,4);
    if (mode>2) throw std::runtime_error("invalid resident mode");
    w.reserve(256*packed_words(mode)+packed_words(2));
    for (int i=0;i<=256;++i) {
        const unsigned tag=i==256 ? 2 : mode;
        offsets[i+1]=offsets[i]+packed_words(tag);
        w.resize(offsets[i+1]);
        std::memcpy(w.data()+offsets[i],&tag,4);
        read_bytes(w.data()+offsets[i]+1,(packed_words(tag)-1)*4);
    }
    for (unsigned cut:{77u,102u,128u}) {
        std::vector<unsigned> owner(257);
        std::array<int,257> left,right;
        left.fill(-1);
        right.fill(-1);
        for (unsigned id=0;id<256;++id) {
            owner[id]=id>=cut;
            if (id<cut) left[id]=int(id);
            else right[id]=int(id-cut);
        }
        left[256]=cut;
        right[256]=256-cut;
        std::vector<float> first(w.begin(),w.begin()+offsets[cut]);
        first.insert(first.end(),w.begin()+offsets[256],w.end());
        int second=int(w.size())-offsets[cut];
        auto start=std::chrono::steady_clock::now();
        Queue nv(nvidia(),first.data(),nullptr,cut+1,int(first.size()),left.data());
        Queue hip(amd(),w.data()+offsets[cut],nullptr,257-cut,second,right.data());
        double init=us_since(start);
        Worker<Queue> worker(nv);
        std::vector<double> samples[4];
        double worst=0;
        unsigned moved=0;
        for (auto& t:tokens) moved+=shared_owner(t.top,cut)==0;
        // Two warmup passes and eight measured passes. Reverse policy order each pass.
        for (int pass=0;pass<10;++pass) for (auto& t:tokens) {
            nv.x=hip.x=t.x.data();
            for (int k=0;k<4;++k) {
                int m=pass%2 ? 3-k : k;
                auto begin=std::chrono::steady_clock::now();
                owner[256]=m==2 ? shared_owner(t.top,cut) : 1;
                auto out=m==0 ? dispatch(owner,t.top,D,nv,hip,false) :
                         m==3 ? dispatch(owner,route_token(gate.data(),t.x.data(),D,scale),D,worker,hip) :
                                dispatch(owner,t.top,D,worker,hip);
                double us=us_since(begin);
                if (pass>=2) samples[m].push_back(us);
                worst=std::max(worst,compare(out.data(),t.ref.data()));
            }
        }
        std::printf("cut=%u MiB=%.1f/%.1f init_ms=%.1f shared_on_cuda=%u/%u max_abs=%.4g",
            cut,first.size()/262144.,second/262144.,init/1000,moved,n,worst);
        for (int m=0;m<4;++m) {
            auto& a=samples[m];
            std::sort(a.begin(),a.end());
            std::printf(" %s=%.1f/%.1f",m==0?"serial":m==1?"fixed":m==2?"adaptive":"route+fixed",
                        a[(a.size()-1)/2],a[(95*a.size()-1)/100]);
        }
        std::puts(" us (p50/p95)");
        std::fflush(stdout);
    }
}
