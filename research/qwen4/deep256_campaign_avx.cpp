// Real separated expert tensors, seeded synthetic activations. One process per prefetch/ISA arm.
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <dirent.h>
#include <sched.h>
#include <set>
#include <unistd.h>
namespace c = strata::kernels::cpu;
static constexpr int H=2048, F=512, N=8, E=96, WARM=32, CALLS=128;
static constexpr uint32_t PAD=0x7f812345;
static void fail(const char* s) { std::fprintf(stderr,"%s\n",s); std::exit(1); }
static void pad(std::vector<float>& x) { for (auto& f:x) std::memcpy(&f,&PAD,4); }
static bool ispad(float f) { uint32_t n; std::memcpy(&n,&f,4); return n==PAD; }
int main(int argc,char** argv) {
    if (argc != 8 || (std::strcmp(argv[1],"avx2") && std::strcmp(argv[1],"vnni")) ||
        (std::strcmp(argv[3],"parity") && std::strcmp(argv[3],"timing")))
        fail("usage: ISA parity-file parity|timing pack gate-offset up-offset down-offset");
    const bool vnni = !std::strcmp(argv[1],"vnni");
    const bool timing = !std::strcmp(argv[3],"timing");
    if (!c::cpu_avx2_ok() || c::cpu_vnni_ok() || !c::iq256_supported(23) ||
        bool(c::iq256_variant() & c::kIq256Vnni)!=vnni ||
        std::getenv("STRATA_IQ_MT_MIN") || c::native_gu_mt_min(23)!=2) fail("unsupported dispatch");
    const char* pf=std::getenv("STRATA_IQ_PREFETCH");
    if (pf && std::strcmp(pf,"0")) fail("unexpected prefetch");
    c::NativeFmt f; std::string err;
    if (!c::native_fmt(23,12,H,F,f,err) || f.gu_row!=1088 || f.d_row!=288 ||
        f.up_off!=557056 || f.down_off!=1114112 || f.bytes!=1703936 || c::MAXT<N) fail("format mismatch");
    std::mt19937 rng(173);
    std::vector<uint8_t> weights(size_t(E)*f.bytes+4096);
    FILE* pack=std::fopen(argv[4],"rb"); if(!pack) fail("pack open");
    std::array<unsigned long long,3> offsets{};
    for(int i=0;i<3;++i) {
        char* end=nullptr; offsets[i]=std::strtoull(argv[5+i],&end,10);
        if(!end || *end || !offsets[i]) fail("pack offset");
    }
    const size_t lengths[3]={f.up_off, f.down_off-f.up_off, f.bytes-f.down_off};
    const size_t dests[3]={0, f.up_off, f.down_off};
    for(int role=0;role<3;++role) for(int e=0;e<E;++e) {
        const auto pos=offsets[role]+size_t(e)*lengths[role];
        if(fseeko(pack,static_cast<off_t>(pos),SEEK_SET) ||
           std::fread(weights.data()+size_t(e)*f.bytes+dests[role],1,lengths[role],pack)!=lengths[role])
            fail("pack range read");
    }
    if(std::fclose(pack)) fail("pack close");
    std::array<std::array<uint8_t,c::kNativeActBytes>,N> aq{};
    std::array<const void*,N> acts{};
    std::array<float,H> x{};
    for(int t=0;t<N;++t) { for(auto& v:x) v=(int(rng()%65536)-32768)/32768.f; c::native_quant_act(f,x.data(),aq[t].data()); acts[t]=aq[t].data(); }
    auto topo=c::detect_cpu_topology(true,c::PoolAffinity::All);
    if(topo.host_core<0 || topo.worker_cores.size()<13) fail("host placement unavailable");
    c::ExpertPool pool(13,true,true,c::PoolAffinity::All,0);
    if (pool.workers()!=13 || pool.worker_cores().size()<13 || pool.placement_line().empty()) fail("pool placement unavailable");
    cpu_set_t host; CPU_ZERO(&host); CPU_SET(topo.host_core,&host);
    if(sched_setaffinity(0,sizeof(host),&host)) fail("host pin failed");
    FILE* out=std::fopen(argv[2],"wbx"); if(!out) fail("parity file");
    std::vector<float> gu(N*(F+2)), gu2(N*(F+2)), down(N*(H+2)), down2(N*(H+2));
    std::array<std::array<uint8_t,c::kNativeHBytes>,N> hq{};
    std::array<const void*,N> hp{}; std::array<float*,N> gp{},g2p{},dp{},d2p{};
    for(int t=0;t<N;++t) { gp[t]=&gu[t*(F+2)+1]; g2p[t]=&gu2[t*(F+2)+1]; dp[t]=&down[t*(H+2)+1]; d2p[t]=&down2[t*(H+2)+1]; hp[t]=hq[t].data(); }
    // Enumerate the complete rotating set outside the timed benchmark.
    std::vector<float> pooled(N*(H+2));
    for(int sample=0;sample<(timing ? 1 : E)*N;++sample) {
        const int nt=sample%N+1;
        auto* blob=weights.data()+size_t(sample/N)*f.bytes;
        pad(gu); pad(gu2); pad(down); pad(down2);
        c::native_gu_rows(f,blob,acts.data(),nt,gp.data(),0,F);
        c::native_gu_rows(f,blob,acts.data(),nt,g2p.data(),0,137);
        c::native_gu_rows(f,blob,acts.data(),nt,g2p.data(),137,F);
        for(int t=nt;t<N;++t) for(int r=0;r<F+2;++r)
            if(!ispad(gu[t*(F+2)+r]) || !ispad(gu2[t*(F+2)+r])) fail("inactive gate overwritten");
        for(int t=0;t<nt;++t) {
            if(!ispad(gu[t*(F+2)]) || !ispad(gu[t*(F+2)+F+1]) || !ispad(gu2[t*(F+2)]) || !ispad(gu2[t*(F+2)+F+1]) || std::memcmp(gp[t],g2p[t],F*4)) fail("gate rows or sentinel");
            for(int r=0;r<F;++r) if(!std::isfinite(gp[t][r])) fail("nonfinite gate");
            c::native_quant_h(f,gp[t],hq[t].data());
        }
        c::native_down_rows(f,blob,hp.data(),nt,dp.data(),0,731);
        c::native_down_rows(f,blob,hp.data(),nt,dp.data(),731,H);
        c::native_down_rows(f,blob,hp.data(),nt,d2p.data(),0,H);
        for(int t=nt;t<N;++t) for(int r=0;r<H+2;++r)
            if(!ispad(down[t*(H+2)+r]) || !ispad(down2[t*(H+2)+r])) fail("inactive down overwritten");
        for(int t=0;t<nt;++t) {
            if(!ispad(down[t*(H+2)]) || !ispad(down[t*(H+2)+H+1]) ||
               !ispad(down2[t*(H+2)]) || !ispad(down2[t*(H+2)+H+1]) ||
               std::memcmp(dp[t],d2p[t],H*4)) fail("down rows or sentinel");
            for(int r=0;r<H;++r) if(!std::isfinite(dp[t][r])) fail("nonfinite down");
            if(std::fwrite(gp[t],4,F,out)!=F || std::fwrite(dp[t],4,H,out)!=H) fail("parity write");
        }
        c::ExpertJobMulti job{}; job.blob=blob; job.nt=nt;
        pad(pooled);
        for(int t=0;t<nt;++t) { job.nact[t]=acts[t]; job.out[t]=&pooled[t*(H+2)+1]; }
        pool.run_split_multi_native(f,&job,1);
        for(int t=nt;t<N;++t) for(int r=0;r<H+2;++r)
            if(!ispad(pooled[t*(H+2)+r])) fail("inactive pool output overwritten");
        for(int t=0;t<nt;++t) {
            if(!ispad(pooled[t*(H+2)]) || !ispad(pooled[t*(H+2)+H+1]) || std::memcmp(job.out[t],dp[t],H*4)) fail("pool parity or sentinel");
        }
    }
    if(std::fclose(out)) fail("parity close");
    DIR* dir=opendir("/proc/self/task"); if(!dir) fail("thread inventory");
    std::set<int> cores; int threads=0;
    while(auto ent=readdir(dir)) {
        char* end=nullptr; long tid=std::strtol(ent->d_name,&end,10);
        if(!end || *end || tid<=0) continue;
        cpu_set_t mask; CPU_ZERO(&mask);
        if(sched_getaffinity(tid,sizeof(mask),&mask) || CPU_COUNT(&mask)!=1) fail("thread affinity");
        for(int i=0;i<CPU_SETSIZE;++i) if(CPU_ISSET(i,&mask)) cores.insert(i);
        ++threads;
    }
    closedir(dir);
    if(threads!=14 || cores.size()!=14 || !cores.count(topo.host_core)) fail("thread placement collision");
    for(int i=0;i<13;++i) if(!cores.count(pool.worker_cores()[i])) fail("worker placement drift");
    if(!timing) {
        std::printf("{\"working_set\":%zu,\"workers\":%d,\"placement\":[",size_t(E)*f.bytes,pool.workers());
        std::printf("%d",topo.host_core);
        for(int i=0;i<13;++i) std::printf(",%d",pool.worker_cores()[i]);
        std::printf("],\"times\":[]}\n");
        return 0;
    }
    out=std::fopen(argv[2],"ab"); if(!out) fail("parity append");
    std::array<c::ExpertJobMulti,12> jobs{};
    std::vector<float> destinations(12*N*(H+2)); pad(destinations);
    std::array<int,12> order{}; for(int i=0;i<12;++i) order[i]=i; std::shuffle(order.begin(),order.end(),rng);
    double times[10]={};
    // Twelve jobs per call. The primary category rotates T2/T3/T4 equally.
    for(int width=0;width<=9;++width) {
        pad(destinations);
        for(int call=0;call<WARM+CALLS;++call) {
            for(int j=0;j<12;++j) {
                auto& job=jobs[j]; job={};
                job.blob=weights.data()+size_t(width==9 ? j : (call*12+j)%E)*f.bytes;
                job.nt=(width==0 || width==9) ? 2+(j%3) : width;
                for(int t=0;t<job.nt;++t) { job.nact[t]=acts[t]; job.out[t]=destinations.data()+(order[j]*N+t)*(H+2)+1; }
            }
            auto a=std::chrono::steady_clock::now(); pool.run_split_multi_native(f,jobs.data(),12); auto b=std::chrono::steady_clock::now();
            if(call>=WARM) times[width]+=std::chrono::duration<double>(b-a).count();
        }
        for(int j=0;j<12;++j) for(int t=0;t<N;++t) {
            float* p=destinations.data()+(order[j]*N+t)*(H+2);
            if(!ispad(p[0]) || !ispad(p[H+1])) fail("timed sentinel");
            if(t>=jobs[j].nt) {
                for(int r=1;r<=H;++r) if(!ispad(p[r])) fail("inactive row changed");
            } else {
                for(int r=1;r<=H;++r) if(!std::isfinite(p[r])) fail("timed nonfinite");
                if(std::fwrite(p+1,4,H,out)!=H) fail("timed parity write");
            }
        }
    }
    if(std::fclose(out)) fail("timed parity close");
    std::printf("{\"working_set\":%zu,\"workers\":%d,\"placement\":[",size_t(E)*f.bytes,pool.workers());
    std::printf("%d",topo.host_core);
    for(int i=0;i<13;++i) std::printf(",%d",pool.worker_cores()[i]);
    std::printf("],\"times\":[");
    for(int i=0;i<=9;++i) std::printf("%s%.17g",i?",":"",times[i]/CALLS);
    std::printf("]}\n");
}
