// Split every projected native pixel into intersections with 500 m squares.
// Coordinates in this function are local to the projected raster origin.
// Compile with clang++ -O3 -std=c++17 -dynamiclib overlap.cpp -o overlap.dylib
#include <algorithm>
#include <cmath>
#include <cstdint>
struct P {double x,y;};
static inline double area(const P* q, int n) {
    double twice=0;
    for(int k=1;k<n-1;k++)
        twice+=(q[k].x-q[0].x)*(q[k+1].y-q[0].y)-
               (q[k].y-q[0].y)*(q[k+1].x-q[0].x);
    return std::abs(twice*.5);
}
template<bool xaxis, bool lower>
static inline int trim(const P* a,int n,P* b,double bound){
    if(n<3)return 0;
    int j=0; P p=a[n-1];
    double v=(xaxis?p.x:p.y)-bound;
    bool ok=lower?(v>=0):(v<=0);
    for(int k=0;k<n;k++) {
        P q=a[k]; double z=(xaxis?q.x:q.y)-bound;
        bool in=lower?(z>=0):(z<=0);
        if(in!=ok) {
            double t=v/(v-z);
            b[j++]={xaxis?bound:p.x+t*(q.x-p.x),xaxis?p.y+t*(q.y-p.y):bound};
        }
        if(in)b[j++]=q;
        p=q;v=z;ok=in;
    }
    return j;
}
extern "C" int intersect(int n,int width,const int32_t* top,
 const double* x,const double* y,const uint8_t* domain,
 int32_t* parent,int32_t* pos,double* mass,double* worst) {
    int ix=0;
    for(int k=0;k<n;k++){
        int left=top[k];
        const int v[4]={left,left+1,left+width+1,left+width};
        P p[4], a[16], b[16];
        double l=1e10,r=-1e10,t=1e10,d=-1e10;
        for(int j=0;j<4;j++){
            p[j]={x[v[j]]-1800000.,6800000.-y[v[j]]};
            l=std::min(l,p[j].x);r=std::max(r,p[j].x);
            t=std::min(t,p[j].y);d=std::max(d,p[j].y);
        }
        int i=int(std::floor(t/500)),j=int(std::floor(l/500));
        int i1=int(std::floor(d/500)),j1=int(std::floor(r/500));
        if(i1-i>1||j1-j>1)return -1;
        double total=area(p,4),sum=0;
        if(!(total>0 && total<16000))return -2;
        for(int row=i;row<=i1;row++)for(int col=j;col<=j1;col++){
            double part=total;
            if(i1!=i||j1!=j){
                int n1=trim<true,true>(p,4,a,col*500.);
                int n2=trim<true,false>(a,n1,b,(col+1)*500.);
                n1=trim<false,true>(b,n2,a,row*500.);
                n2=trim<false,false>(a,n1,b,(row+1)*500.);
                part=area(b,n2);
            }
            sum+=part;
            if(part<=1.e-10 || row<0 || col<0 || row>=11800 || col>=12400)continue;
            int g=row*12400+col;
            if(!domain[g])continue;
            parent[ix]=g;pos[ix]=k;mass[ix]=part;ix++;
        }
        *worst=std::max(*worst,std::abs(total-sum));
    }
    return ix;
}
