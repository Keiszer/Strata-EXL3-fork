#include <cstdint>
#include <cstddef>
#include <cstring>
extern "C" void quantize_row_q8_0_ref(const float*, void*, int64_t);
extern "C" uint64_t mismatch(const uint16_t* x,const unsigned char* q,int rows,int cols,int mode,uint64_t* under) {
 uint64_t bad=0,z=0;
 #pragma omp parallel for num_threads(5) reduction(+:bad,z)
 for (int r=0;r<rows;r++){
  auto src=[](int j){int t=j/128;return ((t%16)*3+t/16)*128+j%128;};
  int row=mode==1?src(r):mode==2&&r>=4096?4096+src(r-4096):r;
  float a[128]; unsigned char b[136];
  for(int c=0;c<cols;c+=128){
   int col=mode==3?src(c):c;
   for(int i=0;i<128;i++){uint32_t u=uint32_t(x[size_t(row)*cols+col+i])<<16;memcpy(a+i,&u,4);}
   quantize_row_q8_0_ref(a,b,128);
   for(int j=0;j<4;j++){
    const auto* p=q+(size_t(r)*cols/32+c/32+j)*34;
    if(memcmp(b+j*34,p,34)!=0){
     if(!p[0]&&!p[1]&&!b[j*34]&&!b[j*34+1])z++;else bad++;
    }
   }
  }
 }
 *under=z;
 return bad;
}
