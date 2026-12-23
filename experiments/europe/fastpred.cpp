// ARM64 exact numerical-tree inference for finite, dense XGBoost max_depth=5.
// No change to comparison thresholds or to the order of float32 additions.
#include <arm_neon.h>
#include <cmath>
#include <thread>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cstdint>

namespace {
using U8=uint8_t;
using V=uint8x16_t;
struct Node{U8 f,rank;};
struct alignas(16) Tree {Node node[32];U8 leaves[4][32];};
static_assert(sizeof(Tree)==192,"unexpected tree alignment");
template<int j> __attribute__((always_inline)) inline V route(const Node *nodes, const V *features) {
    const Node p=nodes[j];
    const V right=vcgeq_u8(features[p.f],vdupq_n_u8(p.rank));
    if constexpr (j>=15) {
        return vsubq_u8(vdupq_n_u8((j-15)*2),right);
    } else {
        const V a=route<2*j+1>(nodes,features);
        const V b=route<2*j+2>(nodes,features);
        return vbslq_u8(right,b,a);
    }
}
__attribute__((always_inline)) inline V lookup(const U8 *v,V key) {
    uint8x16x2_t tab={vld1q_u8(v),vld1q_u8(v+16)};
    return vqtbl2q_u8(tab,key);
}
__attribute__((always_inline)) inline void add(const Tree& t,const V *features, float32x4_t *acc) {
    const V key=route<0>(t.node,features);
    const V a=lookup(t.leaves[0],key), b=lookup(t.leaves[1],key);
    const V c=lookup(t.leaves[2],key), d=lookup(t.leaves[3],key);
    auto ab=vzipq_u8(a,b),cd=vzipq_u8(c,d);
    for (int i=0;i<2;i++) {
        auto q=vzipq_u16(vreinterpretq_u16_u8(ab.val[i]),vreinterpretq_u16_u8(cd.val[i]));
        for(int k=0;k<2;k++)acc[2*i+k]=vaddq_f32(acc[2*i+k],vreinterpretq_f32_u16(q.val[k]));
    }
}
void work(const float *X, int n, int cols, const U8* lut, const float *cuts,
          const Tree* trees,int nt,float base,bool sigmoid,float* out) {
    constexpr int N=32;
    alignas(64) V bins[N][32];
    alignas(64) float32x4_t a[N][4];
    for (int off=0;off<n;off+=16*N) {
        const int len=std::min(n-off,N*16), groups=(len+15)>>4;
        for(int g=0;g<groups;g++){
            for (int t=0;t<4;t++) a[g][t]=vdupq_n_f32(base);
            if(16*g+16>len)std::memset(bins[g],0,sizeof(bins[g]));
        }
        for(int f=0;f<cols;f++) {
            const U8 *tab=lut+65536*f;
            const float* q=cuts+256*f;
            for(int j=0;j<len;j++) {
                float v=X[(off+j)*cols+f];
                unsigned u;
                std::memcpy(&u,&v,4);
                int b=tab[u>>16];
                while(b<255 && v>=q[b])++b;
                reinterpret_cast<U8*>(&bins[j>>4][f])[j&15]=U8(b);
            }
        }
        for (int it=0;it<nt;it++) {
            const Tree& t=trees[it];
            for(int g=0;g<groups;g++)add(t,bins[g],a[g]);
        }
        for(int j=0;j<len;j++){
            float v=reinterpret_cast<const float*>(a)[j];
            out[off+j]=sigmoid?1.f/(1.f+std::exp(-v)):v;
        }
    }
}
}
extern "C" void fp_predict(const float *X, int n, int cols, const U8* lut,
        const float *cuts,const Tree *trees,int nt,float base,int sigmoid,float* out,int threads) {
    std::vector<std::thread> workers;
    for(int t=1;t<threads;t++){
        const int offset=(int)((long long)n*t/threads),end=(int)((long long)n*(t+1)/threads);
        workers.emplace_back(work,X+(long long)offset*cols,end-offset,cols,lut,cuts,trees,nt,base,sigmoid,out+offset);
    }
    work(X,n/threads,cols,lut,cuts,trees,nt,base,sigmoid,out);
    for(auto &th:workers)th.join();
}
