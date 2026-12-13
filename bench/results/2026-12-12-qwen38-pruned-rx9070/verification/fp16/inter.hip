#include "strata/kernels/q8_half.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "inter.hpp"
#include <vector>
#include <cmath>
using namespace strata::kernels;
#define H(call) do{auto status_=(call);if(status_!=hipSuccess){fprintf(stderr,"%s %s\n",#call,hipGetErrorString(status_));exit(1);}}while(0)
int main(int argc,char**argv){
 hipStream_t s;H(hipStreamCreate(&s));
 hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));
 for(int j=1;j<argc;j++){
 FILE*f=fopen(argv[j],"rb");int n,k;if(!f||fread(&n,4,1,f)!=1||fread(&k,4,1,f)!=1)return 2;
 int z=n*k/32, reps=1+(144<<20)/(34*z);
 auto buf=[&](size_t bytes,int copies=0){
 unsigned char*p;H(hipMalloc(&p,bytes*std::max(1,copies)));
 if(copies){std::vector<unsigned char>d(bytes);if(fread(d.data(),1,bytes,f)!=bytes)exit(2);
 H(hipMemcpy(p,d.data(),bytes,hipMemcpyHostToDevice));
 for(int i=1;i<copies;i++)H(hipMemcpy(p+i*bytes,p,bytes,hipMemcpyDeviceToDevice));}
 return p;};
 float*x=(float*)buf(k*6*4,1),*y=(float*)buf(n*6*4),*tmp=(float*)buf(6<<20);
 std::vector<float>ref(6*n),out(6*n); if(fread(ref.data(),4,6*n,f)!=6*n)return 2;
 auto q=buf(34*z,reps);
 H(hipStreamSynchronize(s));
 for(int rows:{1,6})for(int mode:{0,3}){
 auto go=[&](int i){int off=(i%reps)*z;
 if(mode==0){native_quantize_q8_1(x,tmp,k,rows,s);native_mmvq(8,q+34*off,tmp,y,k,n,rows,s);}
 else {
 const auto* ds=(const _Float16*)(q+34*off);
 #define CALL(M,V) q8_half<M,V><<<n/4,128,0,s>>>(ds,x,y,k,n)
 if(rows==1){q8_half_gemv(ds,x,y,k,n,s);}else{CALL(6,16);}
 }
 };
 int count=std::max(48,reps*2);
 for(int i=0;i<count;i++)go(i);
 std::vector<float>times;
 for(int loop=0;loop<7;loop++){
 H(hipEventRecord(a,s));for(int i=0;i<count;i++)go(i);
 H(hipEventRecord(b,s));H(hipEventSynchronize(b));float t;H(hipEventElapsedTime(&t,a,b));times.push_back(t*1000/count);}
 std::sort(times.begin(),times.end());
 H(hipMemcpy(out.data(),y,rows*n*4,hipMemcpyDeviceToHost));
 double d=0,l=0;for(int i=0;i<rows*n;i++){double v=out[i]-ref[i];d+=v*v;l+=ref[i]*ref[i];}
 printf("%d,%d,%d,%s,%.3f,%.6f\n",n,k,rows,mode==0?"Q8_1":"half16",times[3],sqrt(d/l));fflush(stdout);
 }
 for(auto ptr:{q,(unsigned char*)x,(unsigned char*)y,(unsigned char*)tmp})H(hipFree(ptr));fclose(f);
 }}
