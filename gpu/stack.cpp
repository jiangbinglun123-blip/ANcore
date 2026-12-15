#include "banks.hpp"
int wmain(int argc,wchar_t** argv) try {
    if (argc!=2) throw std::runtime_error("pass a GGUF shard via stack.py");
    _setmode(_fileno(stdin),_O_BINARY);
    char magic[4];
    read_exact(stdin,magic,4);
    unsigned depth=get<unsigned>(), n=get<unsigned>(), cut=get<unsigned>();
    if (std::memcmp(magic,"TR03",4) || !depth || depth>40 || !n || n>32 || !cut || cut>=256)
        throw std::runtime_error("bad stack descriptor");
    Banks banks(argv[1],depth,n,cut);
    auto& layers=banks.layers;
    auto& owner=banks.owner;
    auto& worker=banks.worker;
    auto& cursor=banks.cursor;
    double worst=0;
    std::vector<double> times[2];
    for (int pass=0;pass<12;++pass) for (unsigned t=0;t<n;++t) for (int k=0;k<2;++k) {
        const bool parallel=(pass+k)%2;
        double sweep=0;
        for (auto& l:layers) {
            auto& s=l.samples[t];
            auto begin=Clock::now();
            auto picks=route_token(l.gate.data(),s.x.data(),D,l.scale);
            cursor.current=l.q[0].get();
            cursor.current->x=l.q[1]->x=s.x.data();
            auto out=parallel ? dispatch(owner,picks,D,worker,*l.q[1]) :
                                dispatch(owner,picks,D,*cursor.current,*l.q[1],false);
            sweep+=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
            for (int i=0;i<8;++i) if (s.ids[i]!=picks[i].expert) throw std::runtime_error("router mismatch");
            for (int j=0;j<D;++j) {
                const double err=std::abs(double(out[j])-s.ref[j]);
                if (!std::isfinite(err) || err>2e-5+2e-4*std::abs(s.ref[j])) throw std::runtime_error("output mismatch");
                worst=std::max(worst,err);
            }
        }
        if (pass>=2) times[parallel].push_back(sweep);
    }
    for (int i=0;i<2;++i) {
        auto& a=times[i];
        std::sort(a.begin(),a.end());
        std::printf("%s n=%zu sweep p50/p95 %.3f/%.3f ms\n",i?"worker":"serial",a.size(),a[(a.size()-1)/2],a[(95*a.size()-1)/100]);
    }
    std::printf("checked %u layers x %u inputs max_abs=%.6g\n",depth,n,worst);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
