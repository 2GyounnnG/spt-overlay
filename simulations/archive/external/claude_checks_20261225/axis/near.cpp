// Ordered neighbour counts within several radii at once; frames f and f+shift. After sp11a's kernels.cpp, cells as wide as the largest radius. Also its packing of linked steps. Claude, 2026-12-26.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
extern "C" void near(const double *xy,const int32_t *off,int frames,int shift,int wrap,int nr,const double *rad,uint64_t *out){
  const int size=off[frames]; for(int k=0;k<=nr;++k) out[k]=0; if(!size) return; double S=0; for(int k=0;k<nr;++k) S=std::max(S,rad[k]);
  double x0=xy[0],x1=xy[0],y0=xy[1],y1=xy[1]; for(int i=0;i<size;++i){x0=std::min(x0,xy[2*i]);x1=std::max(x1,xy[2*i]);y0=std::min(y0,xy[2*i+1]);y1=std::max(y1,xy[2*i+1]);}
  const int cols=int((x1-x0)/S)+3,rows=int((y1-y0)/S)+3,cells=cols*rows; std::vector<int> pc(size),head(cells),next(size); std::vector<uint64_t> n(nr,0);
  for(int f=0;f<frames;++f){ int g=f+shift; if(g>=frames&&!wrap) break; g%=frames; std::fill(head.begin(),head.end(),-1);
    for(int j=off[g];j<off[g+1];++j){int c=(int((xy[2*j+1]-y0)/S)+1)*cols+int((xy[2*j]-x0)/S)+1; next[j]=head[c]; head[c]=j;}
    out[nr]+=off[f+1]-off[f];
    for(int i=off[f];i<off[f+1];++i){int c=(int((xy[2*i+1]-y0)/S)+1)*cols+int((xy[2*i]-x0)/S)+1;
      for(int r=-1;r<=1;++r) for(int q=-1;q<=1;++q) for(int j=head[c+r*cols+q];j>=0;j=next[j]) if(i!=j){double dx=xy[2*i]-xy[2*j],dy=xy[2*i+1]-xy[2*j+1],d=dx*dx+dy*dy; for(int k=0;k<nr;++k) n[k]+=d<=rad[k]*rad[k];}}}
  for(int k=0;k<nr;++k) out[k]=n[k]; }
