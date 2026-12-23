// CPU exact squared Euclidean search using double-precision Accelerate and a size-25 heap.
#include <Accelerate/Accelerate.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <utility>
#include <limits>
using namespace std;
using Pair=pair<double,int>;
struct Heap {
 Pair h[25]; int count=0;
 inline void add(double x,int j){
   if(count<25){h[count++]={x,j}; push_heap(h,h+count);}
   else if(x<h[0].first){
    pop_heap(h,h+25);h[24]={x,j};push_heap(h,h+25);
   }
 }
};
extern "C" void near25(const double *a,const double *x,const double *targets,double *out,int m,int n,int d){
 const int sub=256, w=2048;
 vector<double> r(n),q(sub),u(sub*w);
 for(int j=0;j<n;j++)for(int k=0;k<d;k++)r[j]+=a[j*d+k]*a[j*d+k];
 for(int i=0;i<m;i+=sub){
   vector<Heap> all(sub),wet(sub);
   int b=min(sub,m-i);
   for(int j=0;j<b;j++){q[j]=0;for(int k=0;k<d;k++)q[j]+=x[(i+j)*d+k]*x[(i+j)*d+k];}
   for(int half=0;half<2;half++){
    for(int l=half*n/2;l<(half+1)*n/2;l+=w){
     int z=min(w,(half+1)*n/2-l);
     cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,b,z,d,-2.,x+i*d,d,a+l*d,d,0.,u.data(),z);
     for(int j=0;j<b;j++){
       auto &h=all[j];
       const double *row=u.data()+j*z;
       double threshold=h.count==25?h.h[0].first-q[j]:numeric_limits<double>::infinity();
       for(int t=0;t<z;t++){
        double a2=row[t]+r[l+t];
        if(a2<=threshold){
         h.add(max(0.,a2+q[j]),l+t);
         if(h.count==25)threshold=h.h[0].first-q[j];
        }
       }
     }
    }
    if(half==0)wet=all;
   }
   for(int j=0;j<b;j++)for(int k=0;k<2;k++){
    auto &h=k==0?all[j]:wet[j];
    double s=0,y[4]={0};bool zero=false;
    for(auto &it:h.h)if(it.first<1.e-10){
      double dd=0;for(int f=0;f<d;f++){double v=x[(i+j)*d+f]-a[it.second*d+f];dd+=v*v;}
      it.first=dd;if(dd==0)zero=true;
    }
    for(auto it:h.h){
     double weight=zero?double(it.first==0):1./sqrt(it.first);
     s+=weight;
     for(int v=k?1:0;v<(k?4:1);v++)y[v]+=weight*targets[it.second*4+v];
    }
    for(int v=k?1:0;v<(k?4:1);v++)out[(i+j)*4+v]=y[v]/s;
   }
 }
}
