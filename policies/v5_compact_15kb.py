# Zero-NN, Zero-Gradient Biophysical Regulatory Grammar (<15 KB, <300 LoC Edition)
import os, hashlib, ctypes as ct, subprocess as sp
import numpy as np
from scipy.linalg import solve

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "cpp_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
STAGE2_USES_STATE = True
RIDGE_LAMBDAS = [800., 2500., 7500., 22000., 65000., 180000.]
N_PWM, N_PROX, N_DIST, N_HEL = 116, 28, 24, 16
TOP_K6Z, TOP_K7, TOP_K8, TOP_GKM = 250, 380, 300, 600

def build_aux_targets(y):
  d, h = y[:,0].astype(np.float32), y[:,1].astype(np.float32)
  return np.column_stack([d, h, d>.5, h>.5, np.maximum(0.,d-.8), np.maximum(0.,h-.8),
                          np.minimum(0.,d+.6), np.minimum(0.,h+.6), d-.55*h, np.maximum(d,h)]).astype(np.float32)

def get_subblock_slices(st): return st["subblock_slices"]

CPP_SRC = r"""
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <omp.h>
static inline float bimod(float r){return .3f+.7f*expf(-.5f*(r/26.f)*(r/26.f))+.32f*expf(-.5f*((r-98.f)/15.f)*((r-98.f)/15.f));}
static inline void rzones(float r,float z[6]){
  const float kn[6]={0.f,18.f,38.f,64.f,92.f,118.f}; for(int k=0;k<6;++k)z[k]=0.f;
  if(r<=0.f){z[0]=1.f;return;} if(r>=118.f){z[5]=1.f;return;}
  for(int k=0;k<5;++k)if(r>=kn[k]&&r<=kn[k+1]){float t=(r-kn[k])/(kn[k+1]-kn[k]);z[k]=1.f-t;z[k+1]=t;return;}
}
static inline float fexp(float x){
  x=std::max(-12.f,std::min(12.f,x)); float fx=x*1.44269504f; int32_t k=(int32_t)(fx+(fx>=0.f?.5f:-.5f));
  float r=x-k*.69314718f, p=1.f+r*(1.f+r*(.5f+r*(.16666667f+r*.04166667f))), pw;
  int32_t ki=(k+127)<<23; memcpy(&pw,&ki,4); return p*pw;
}
static inline int gkm_ls(uint32_t c,int vr,uint32_t g[8],int of[8]){
  int n=0; if(vr>=7){g[n]=((c>>2)&0xFC0u)|(c&0x3Fu);of[n++]=3;}
  if(vr>=8){
    g[n]=(1u<<12)|((c>>4)&0xFC0u)|(c&0x3Fu);of[n++]=3; g[n]=(4u<<12)|((c>>4)&0xF00u)|((c>>2)&0x0F0u)|(c&0x00Fu);of[n++]=3;
    g[n]=(5u<<12)|((c>>4)&0xC00u)|((c>>2)&0x3FCu)|(c&0x003u);of[n++]=3; g[n]=(6u<<12)|((c>>4)&0xF00u)|((c>>2)&0x0FCu)|(c&0x003u);of[n++]=3;
    g[n]=(7u<<12)|((c>>4)&0xC00u)|((c>>2)&0x3F0u)|(c&0x00Fu);of[n++]=3;
  }
  if(vr>=9){g[n]=(2u<<12)|((c>>6)&0xFC0u)|(c&0x3Fu);of[n++]=4;}
  if(vr>=10){g[n]=(3u<<12)|((c>>8)&0xFC0u)|(c&0x3Fu);of[n++]=5;} return n;
}
static inline void pool3(const float* tr,int W,float& m22,float& s22,float& m45){
  float w22[240],cur=0.f,bp,pm=0.f; m22=m45=0.f;
  for(int p=0;p<W;++p){cur+=tr[p];if(p>=22)cur-=tr[p-22];if(p>=21){w22[p-21]=cur;if(cur>m22)m22=cur;}}
  bp=m22; for(int p=24;p<W-21;++p){if(w22[p-24]>pm)pm=w22[p-24];if(pm+w22[p]>bp)bp=pm+w22[p];} s22=std::max(0.f,bp-m22);
  cur=0.f; for(int p=0;p<W;++p){cur+=tr[p];if(p>=45)cur-=tr[p-45];if(cur>m45)m45=cur;}
}
extern "C" void screen_c5(const uint8_t* seq,const uint8_t* rc,int N,int L,const float* yd,const float* yh,const float* ydh,const float* yhh,
  const int32_t* m6,int n6,const int32_t* m7,int n7,const int32_t* m8,int n8,double* o6,double* o7,double* o8,double* og){
  const int ng=32768; double wp[256]; for(int p=0;p<L;++p)wp[p]=bimod(fabsf(p-124.f));
  #pragma omp parallel
  {
    double *l6=new double[3*n6](),*l7=new double[5*n7](),*l8=new double[3*n8](),*lg=new double[3*ng]();
    #pragma omp for schedule(static)
    for(int i=0;i<N;++i){
      double vd=yd[i],vh=yh[i],vdh=ydh[i],vhh=yhh[i];
      for(int st=0;st<2;++st){
        const uint8_t* s=(st?rc:seq)+(size_t)i*L; uint32_t c=0,gs[8]; int vr=0,of[8];
        for(int p=0;p<L;++p){
          if(s[p]>3){vr=0;c=0;continue;} c=((c<<2)|s[p])&0xFFFFFu; vr++;
          if(vr>=6){int j=m6[c&0xFFFu];double w=wp[p-2];l6[j]+=w;l6[n6+j]+=w*vd;l6[2*n6+j]+=w*vh;}
          if(vr>=7){int j=m7[c&0x3FFFu];double w=wp[p-3];l7[j]+=w;l7[n7+j]+=w*vd;l7[2*n7+j]+=w*vh;l7[3*n7+j]+=w*vdh;l7[4*n7+j]+=w*vhh;}
          if(vr>=8){int j=m8[c&0xFFFFu];double w=wp[p-3];l8[j]+=w;l8[n8+j]+=w*vd;l8[2*n8+j]+=w*vh;}
          int m=gkm_ls(c,vr,gs,of); for(int k=0;k<m;++k){uint32_t j=gs[k];double w=wp[p-of[k]];lg[j]+=w;lg[ng+j]+=w*vd;lg[2*ng+j]+=w*vh;}
        }
      }
    }
    #pragma omp critical
    {for(int k=0;k<3*n6;++k)o6[k]+=l6[k];for(int k=0;k<5*n7;++k)o7[k]+=l7[k];for(int k=0;k<3*n8;++k)o8[k]+=l8[k];for(int k=0;k<3*ng;++k)og[k]+=lg[k];}
    delete[]l6;delete[]l7;delete[]l8;delete[]lg;
  }
}
extern "C" void build_pwms_c5(const uint8_t* seq,const uint8_t* rc,int N,int L,const float* rw,const int32_t* roles,const int32_t* seeds,int M,double* out){
  #pragma omp parallel
  {
    double *lo=new double[M*448]();
    #pragma omp for schedule(static)
    for(int i=0;i<N;i+=2){
      const float* w=rw+(size_t)i*5;
      for(int st=0;st<2;++st){
        const uint8_t* s=(st?rc:seq)+(size_t)i*L;
        for(int p=0;p<=L-12;++p){
          uint8_t oa=0; for(int j=0;j<12;++j)oa|=s[p+j]; if(oa>3)continue;
          uint32_t c7=(s[p+2]<<12)|(s[p+3]<<10)|(s[p+4]<<8)|(s[p+5]<<6)|(s[p+6]<<4)|(s[p+7]<<2)|s[p+8];
          for(int m=0;m<M;++m){
            uint32_t df=c7^(uint32_t)seeds[m]; int mm=__builtin_popcount((df|(df>>1))&0x1555u);
            if(mm<=2){
              double mw=(mm==0)?1.:((mm==1)?.85:.20),wf=mw*w[roles[m]],*b=lo+m*448;
              for(int j=0;j<12;++j){b[48+j*4+s[p+j]]+=mw;if(wf>0)b[j*4+s[p+j]]+=wf;}
              for(int j=0;j<11;++j){int d2=(s[p+j]<<2)|s[p+j+1];b[272+j*16+d2]+=mw;if(wf>0)b[96+j*16+d2]+=wf;}
            }
          }
        }
      }
    }
    #pragma omp critical
    {for(int k=0;k<M*448;++k)out[k]+=lo[k];} delete[]lo;
  }
}
extern "C" void extract_c5(const uint8_t* seq,const uint8_t* rc,int N,int L,int mode,const float* lL,const float* lM,const float* lR,
  const int32_t* roles,int M,const uint8_t* at5,const int32_t* m5,int n5,const int32_t* m6,int n6,const int32_t* s6z,int k6z,
  const int32_t* s7,int k7,const int32_t* s8,int k8,const int32_t* sg,float* out,int D){
  const int W=L-11,np=28,nd=24,nh=16,o_p=104,o_x=o_p+M*11,o_d=o_x+406,o_c=o_d+300,o_s=o_c+136,o_2=o_s+136,o5=o_2+2,o6=o5+n5,oz=o6+n6,o7=oz+2*k6z,o8=o7+k7,og=o8+k8;
  float pz[256][6],pb[256],bz[256][6],dz[256][6],wb[256],ws[256],wt[256],znb[6]={0},znd[6]={0},hc[64],hs[64],gw[4]={1.f,.85f,.6f,.3f};
  for(int p=0;p<W;++p){float r=fabsf(p+5.5f-124.f);rzones(r,pz[p]);pb[p]=bimod(r);}
  for(int p=0;p<L;++p){float r=fabsf(p-124.f);rzones(r,bz[p]);for(int z=0;z<6;++z)znb[z]+=2.f*bz[p][z];wb[p]=bimod(r);}
  for(int p=0;p<L-1;++p){float r=fabsf(p+.5f-124.f);rzones(r,dz[p]);for(int z=0;z<6;++z)znd[z]+=2.f*dz[p][z];}
  for(int p=0;p<=L-6;++p){float r=fabsf(p+2.5f-124.f);ws[p]=expf(-.5f*(r/18.f)*(r/18.f));wt[p]=expf(-.5f*((r-52.f)/18.f)*((r-52.f)/18.f));}
  for(int d=0;d<64;++d){float e=expf(-d/28.f);hc[d]=e*cosf(6.2831853f*d/10.5f);hs[d]=e*sinf(6.2831853f*d/10.5f);}
  #pragma omp parallel for schedule(static)
  for(int i=0;i<N;++i){
    float* r=out+(size_t)i*D; memset(r,0,sizeof(float)*D); const uint8_t *sf=seq+(size_t)i*L,*sr=rc+(size_t)i*L;
    int mac=0,maf=0,mgc=0,cc=0,cf=0,cg=0,p4c=0,p8c=0,p4f=0,tda=0,vk=0,k3[64]={0},gfc=0,gff=0,gr4=0;
    for(int p=0;p<L;++p){
      uint8_t b=sf[p]; bool ic=(p>=78&&p<=170);
      if(b==0||b==3){cg=0;if(ic){if(++cc>mac)mac=cc;cf=0;}else{if(++cf>maf)maf=cf;cc=0;}}else if(b==1||b==2){cc=cf=0;if(++cg>mgc)mgc=cg;}else cc=cf=cg=0;
      if(p>=3&&(b|sf[p-1]|sf[p-2]|sf[p-3])<=3){
        bool a4=(b==0||b==3)&&(sf[p-1]==0||sf[p-1]==3)&&(sf[p-2]==0||sf[p-2]==3)&&(sf[p-3]==0||sf[p-3]==3);
        if(b==sf[p-1]&&b==sf[p-2]&&b==sf[p-3]&&(b==0||b==3)){if(fabsf(p-125.5f)<=46.f)p4c++;else p4f++;}
        if(a4&&b==sf[p-2]&&sf[p-1]==sf[p-3]&&b!=sf[p-1])tda++;
      }
      if(p>=7&&(b==0||b==3)){bool sm=true;for(int u=1;u<=7;++u)if(sf[p-u]!=b)sm=false;if(sm&&fabsf(p-127.5f)<=48.f)p8c++;}
      if(p>=2&&(b|sf[p-1]|sf[p-2])<=3){k3[(sf[p-2]<<4)|(sf[p-1]<<2)|b]++;vk++;}
    }
    for(int st=0;st<2;++st){const uint8_t* s=st?sr:sf;for(int p=0;p<=L-5;++p){
      uint8_t a=s[p],b=s[p+1],c=s[p+2],d=s[p+3],e=s[p+4]; if((a|b|c|d|e)>3)continue;
      if((a==0||a==2)&&(b==0||b==2)&&(c==0||c==2)&&(d==0||d==2)&&(e==0||e==2)){int g=(a==2)+(b==2)+(c==2)+(d==2)+(e==2);if(g>=2&&g<=4){if(fabsf(p-122.f)<=50.f)gfc++;else gff++;}}
      if(a==2&&b==2&&c==2&&d==2)gr4++;
    }}
    float ent=0.f; if(vk>0)for(int c=0;c<64;++c)if(k3[c]>0){float pr=(float)k3[c]/vk;ent-=pr*logf(pr);}
    int16_t c6[2][250]; int32_t lf[240],mf[240],rf[240],lr[240],mr[240],rr[240];
    for(int st=0;st<2;++st){for(int p=0;p<=L-6;++p)c6[st][p]=-1; const uint8_t* s=st?sr:sf; int c=0,v=0; for(int p=0;p<L;++p){if(s[p]>3){v=0;c=0;}else{c=((c<<2)|s[p])&0xFFF;if(++v>=6)c6[st][p-5]=c;}}}
    for(int p=0;p<W;++p){int q=W-1-p,a=c6[0][p],b=c6[0][p+6],c=c6[1][q],d=c6[1][q+6];if(a>=0&&b>=0&&c>=0&&d>=0){lf[p]=a;rf[p]=b;mf[p]=((a&3)<<2)|(b>>10);lr[p]=c;rr[p]=d;mr[p]=((c&3)<<2)|(d>>10);}else{lf[p]=rf[p]=lr[p]=rr[p]=4096;mf[p]=mr[p]=16;}}
    int npk[32]={0},pkp[32][240]; float pkv[32][240],prl[5][240]={{0}},zt[6]={0},rt[5]={0},dtf=0,ttf=0,cad=0,cah=0,ef[240],er[240],za[240],pa[240],oa[240];
    for(int m=0;m<M;++m){
      const float *tL=lL+(size_t)m*4097,*tM=lM+(size_t)m*17,*tR=lR+(size_t)m*4097; int rl=roles[m];
      for(int p=0;p<W;++p){ef[p]=tL[lf[p]]+tM[mf[p]];er[p]=tL[lr[p]]+tM[mr[p]];}
      for(int p=0;p<W;++p){ef[p]+=tR[rf[p]];er[p]+=tR[rr[p]];}
      float olo=0,mxe=-10,zo[6]={0},rs=0,bs=0,tor=0,ctd=0; bool ah=false;
      for(int p=0;p<W;++p){
        float em=std::max(ef[p],er[p]); za[p]=pa[p]=0; if(em<-20.f)continue;
        if(!mode&&em+.7f*pb[p]>mxe)mxe=em+.7f*pb[p]; if(!mode&&em>2.f)olo+=pb[p]/(1.f+fexp(-.95f*(em-4.5f)));
        if(em>3.2f){float zf=(ef[p]>2.5f)?fexp(1.25f*(ef[p]-6.1f)):0.f,zr=(er[p]>2.5f)?fexp(1.25f*(er[p]-6.1f)):0.f;za[p]=zf+zr;pa[p]=(zf-zr)/(za[p]+1e-6f);ah=true;}
      }
      if(ah){
        for(int p=0;p<W;++p){
          float op=0; if(za[p]>0){float wz=za[p];for(int k=1;k<=3;++k)wz+=gw[k]*(((p-k>=0)?za[p-k]:0.f)+((p+k<W)?za[p+k]:0.f));op=za[p]/(1.f+wz);}
          oa[p]=op; if(op>0){rs+=op;bs+=pb[p]*op;prl[rl][p]+=op;for(int z=0;z<6;++z){float v=pz[p][z]*op;zo[z]+=v;zt[z]+=v;}}
        }
        if(!mode){
          int lp[240],nl=0; float lv[240],lpl[240];
          for(int p=0;p<W;++p)if(oa[p]>.14f&&oa[p]>=((p>0)?oa[p-1]:0.f)&&oa[p]>=((p+1<W)?oa[p+1]:0.f)){lp[nl]=p;lv[nl]=oa[p];lpl[nl]=pa[p];nl++;}
          for(int a=0;a<nl;++a)for(int b=a+1;b<nl;++b){int d=lp[b]-lp[a];if(d>=4&&d<=6)ctd+=lv[a]*lv[b];if(d>=5&&d<=36)tor+=lv[a]*lv[b]*lpl[a]*lpl[b];}
          if(m<np){npk[m]=nl;for(int k=0;k<nl;++k){pkp[m][k]=lp[k];pkv[m][k]=lv[k];}}
        }
      }
      dtf+=tanhf(rs); ttf+=rs; rt[rl]+=rs; if(mode){r[m]=log1pf(bs);continue;}
      if(rl==0)cad+=zo[0]+zo[1]; else if(rl==1)cah+=zo[0]+zo[1];
      int bi=o_p+m*11; for(int z=0;z<6;++z)r[bi+z]=log1pf(zo[z]);
      r[bi+6]=log1pf(olo); r[bi+7]=(mxe<-5.f)?-5.f:mxe*.2f; r[bi+8]=log1pf(std::max(0.f,rs-.8f)); r[bi+9]=tor; r[bi+10]=log1pf(ctd);
    }
    float cd=0,ch=0,crd=0,crh=0,qd=0,qh=0;
    for(int p=0;p<W;++p){
      cd+=prl[0][p]+.5f*prl[2][p]; ch+=prl[1][p]+.5f*prl[2][p]; crd+=prl[3][p]; crh+=prl[4][p];
      if(p>=25){cd-=prl[0][p-25]+.5f*prl[2][p-25];ch-=prl[1][p-25]+.5f*prl[2][p-25];crd-=prl[3][p-25];crh-=prl[4][p-25];}
      if(p>=24){qd+=cd*crd;qh+=ch*crh;}
    }
    if(mode){
      float a,b,c,d,e,f; pool3(prl[0],W,a,b,c); pool3(prl[1],W,d,e,f); for(int z=0;z<6;++z)r[M+z]=log1pf(zt[z]);
      r[M+6]=log1pf(rt[0]);r[M+7]=log1pf(rt[1]);r[M+8]=log1pf(rt[2]);r[M+9]=log1pf(rt[3]+rt[4]);r[M+10]=log1pf(a);r[M+11]=log1pf(d);
      r[M+12]=log1pf(qd);r[M+13]=log1pf(qh);r[M+14]=log1pf(dtf);r[M+15]=dtf/(ttf+.5f);
      int gc1=0,n1=0,gc2=0,n2=0,cp=0,nd2=0;
      for(int st=0;st<2;++st){const uint8_t* s=st?sr:sf;for(int p=0;p<L;++p){
        if(s[p]<=3){float u=fabsf(p-124.f);if(u<=36.f){n1++;if(s[p]==1||s[p]==2)gc1++;}else if(u>=75.f){n2++;if(s[p]==1||s[p]==2)gc2++;}}
        if(p+1<L&&(s[p]|s[p+1])<=3){nd2++;if(s[p]==1&&s[p+1]==2)cp++;}
      }}
      float fc=(float)gc1/std::max(n1,1),ff=(float)gc2/std::max(n2,1),fg=.5f*(fc+ff),gt=(float)(gfc+gff);
      r[M+16]=fc;r[M+17]=ff;r[M+18]=((float)cp/std::max(nd2,1))/(fg*fg+.02f);r[M+19]=mac/15.f;r[M+20]=log1pf(p4c);r[M+21]=gt/(gt+14.f);r[M+22]=log1pf(gr4);r[M+23]=ent; continue;
    }
    r[0]=mac/15.f;r[1]=maf/15.f;r[2]=mgc/15.f;r[3]=log1pf(p4c);r[4]=log1pf(p8c);r[5]=log1pf(p4f);r[6]=log1pf(tda);
    r[7]=log1pf(gfc);r[8]=gfc/(gfc+12.f);r[9]=log1pf(gff);r[10]=gff/(gff+12.f);r[11]=log1pf(gr4);r[12]=ent;
    for(int st=0;st<2;++st){const uint8_t* s=st?sr:sf;
      for(int p=0;p<L;++p)if(s[p]==1||s[p]==2)for(int z=0;z<6;++z)r[13+z]+=bz[p][z];
      for(int p=0;p<L-1;++p){uint8_t u=s[p],v=s[p+1];if((u|v)>3)continue;int d2=(u<<2)|v;if(d2==6)for(int z=0;z<6;++z)r[19+z]+=dz[p][z];
        if((u==0||u==3)&&(v==0||v==3))for(int z=0;z<6;++z)r[25+z]+=dz[p][z]; float rd=fabsf(p+.5f-124.f); int rg=(rd<34.f)?0:((rd<78.f)?1:2);
        r[31+rg*16+d2]+=(rg==0)?(.5f/68.f):((rg==1)?(.5f/88.f):(.5f/92.f));}}
    for(int z=0;z<6;++z){r[13+z]/=std::max(znb[z],1.f);r[19+z]/=std::max(znd[z],1.f);r[25+z]/=std::max(znd[z],1.f);}
    float gcc=.5f*(r[13]+r[14]),cpc=.5f*(r[19]+r[20]),gcg=0,cpg=0; for(int z=0;z<6;++z){gcg+=r[13+z]/6.f;cpg+=r[19+z]/6.f;}
    r[79]=cpc/(gcc*gcc+.02f);r[80]=cpg/(gcg*gcg+.02f);r[81]=r[13]-r[15];r[82]=r[17]-r[15];
    for(int u=0;u<5;++u){float a,b,c;pool3(prl[u],W,a,b,c);r[83+u*3]=log1pf(a);r[84+u*3]=log1pf(b);r[85+u*3]=log1pf(c);}
    float dzc=std::max(0.f,r[0]-.65f); r[98]=log1pf(qd);r[99]=log1pf(qh);r[100]=log1pf(cad*dzc);r[101]=log1pf(cah*dzc);r[102]=log1pf(dtf);r[103]=dtf/(ttf+.5f);
    int pp=0,pd=0,ph=0; float hps=0,his=0;
    for(int a=0;a<np;++a)for(int b=a;b<np;++b){
      float sp=0,sd=0,vc=0,vs=0;
      for(int ia=0;ia<npk[a];++ia)for(int ib=(a==b?ia+1:0);ib<npk[b];++ib){
        int d=abs(pkp[a][ia]-pkp[b][ib]); if(d<5)continue; float pr=pkv[a][ia]*pkv[b][ib];
        if(d<=25)sp+=pr; else if(d<=150)sd+=pr; if(a<nh&&b<nh&&d>=6&&d<=45){vc+=pr*hc[d];vs+=pr*hs[d];}}
      r[o_x+pp++]=log1pf(sp); if(a!=b)hps+=sp; if(a<nd&&b<nd)r[o_d+pd++]=log1pf(sd);
      if(a<nh&&b<nh){r[o_c+ph]=vc;r[o_s+ph]=vs;if(vc>0)his+=vc;ph++;}}
    r[o_2]=log1pf(hps);r[o_2+1]=log1pf(his);
    int16_t ls[256];
    for(int st=0;st<2;++st){std::fill(ls,ls+256,-10);const uint8_t* s=st?sr:sf;uint32_t c=0,gs[8];int vr=0,of[8];
      for(int p=0;p<L;++p){if(s[p]>3){vr=0;c=0;continue;}c=((c<<2)|s[p])&0xFFFFFu;vr++;
        if(vr>=5){uint32_t c5=c&0x3FFu;float dm=(p-ls[c5&255]<4)?(at5[c5]?.18f:.82f):1.f;ls[c5&255]=p;r[o5+m5[c5]]+=dm*wb[p-2];
          if(vr>=6){uint32_t c6v=c&0xFFFu;r[o6+m6[c6v]]+=dm*wb[p-2];int iz=s6z[c6v];if(iz>=0){r[oz+iz]+=dm*ws[p-5];r[oz+k6z+iz]+=dm*wt[p-5];}}
          if(vr>=7){int j=s7[c&0x3FFFu];if(j>=0)r[o7+j]+=dm*wb[p-3];} if(vr>=8){int j=s8[c&0xFFFFu];if(j>=0)r[o8+j]+=dm*wb[p-3];}
          int m=gkm_ls(c,vr,gs,of);for(int k=0;k<m;++k){int j=sg[gs[k]];if(j>=0)r[og+j]+=wb[p-of[k]];}}}}
    for(int d=o5;d<D;++d)r[d]=log1pf(r[d]);
  }
}
"""

def _rc(c, k):
  r = 0
  for _ in range(k): r = (r<<2)|(3-(c&3)); c >>= 2
  return r
def _c2s(c, k): return "".join("ACGT"[(c>>(2*(k-1-i)))&3] for i in range(k))
def _cmap(k):
  mp, d, nm = np.zeros(4**k, np.int32), {}, []
  for c in range(4**k):
    rc = _rc(c, k); cn = min(c, rc)
    if cn not in d: d[cn] = len(nm); a, b = _c2s(c, k), _c2s(rc, k); nm.append(f"k{k}_{a}" if a==b else f"k{k}_{min(a,b)}/{max(a,b)}")
    mp[c] = d[cn]
  return mp, nm

_MAPS, _LIB = None, None
def _init():
  global _MAPS, _LIB
  if _LIB is None:
    so, cp = os.path.join(CACHE_DIR, "libc5s.so"), os.path.join(CACHE_DIR, "c5s.cpp")
    if not os.path.exists(so) or not os.path.exists(cp) or open(cp).read() != CPP_SRC:
      open(cp, "w").write(CPP_SRC); sp.check_call(["g++","-O3","-march=native","-fopenmp","-shared","-fPIC",cp,"-o",so])
    _LIB = ct.CDLL(so)
  if _MAPS is None:
    m5,nm5=_cmap(5); m6,nm6=_cmap(6); m7,nm7=_cmap(7); m8,nm8=_cmap(8)
    at5 = np.array([all(x in "AT" for x in _c2s(c,5)) for c in range(1024)], np.uint8)
    rm, ml = {0:0,1:1,2:2,3:3,4:4,5:5,6:7,7:6}, ["XXX.XXX","XXX..XXX","XXX...XXX","XXX....XXX","XX.XX.XX","X.XXXX.X","XX.XXX.X","X.XXX.XX"]
    mg, gc, nmg = np.zeros(32768, np.int32), {}, []
    for m in range(8):
      for c in range(4096):
        g, rg = (m<<12)|c, (rm[m]<<12)|_rc(c,6); cn = min(g, rg)
        if cn not in gc: gc[cn] = len(nmg); nmg.append(f"gkm_{ml[m]}_{_c2s(c,6)}")
        mg[g] = gc[cn]
    _MAPS = (at5, m5, nm5, m6, nm6, m7, nm7, m8, nm8, mg, nmg)
  return _LIB, _MAPS

def discover(seq_u8, rc_u8, bit4, rc_bit4, y):
  lib, (at5, m5, nm5, m6, nm6, m7, nm7, m8, nm8, mg, nmg) = _init()
  N, L = seq_u8.shape; n6, n7, n8 = len(nm6), len(nm7), len(nm8); ptr = lambda a: a.ctypes.data_as(ct.c_void_p)
  yd, yh = (y[:,0]-y[:,0].mean()).astype(np.float32), (y[:,1]-y[:,1].mean()).astype(np.float32)
  ydh, yhh = np.maximum(0.,y[:,0]-1.2), np.maximum(0.,y[:,1]-1.2)
  ydh, yhh = (ydh-ydh.mean()).astype(np.float32), (yhh-yhh.mean()).astype(np.float32)
  o6, o7, o8, og = np.zeros((3,n6)), np.zeros((5,n7)), np.zeros((3,n8)), np.zeros((3,32768))
  sc, rc = np.ascontiguousarray(seq_u8, np.uint8), np.ascontiguousarray(rc_u8, np.uint8)
  lib.screen_c5(ptr(sc),ptr(rc),N,L,ptr(yd),ptr(yh),ptr(ydh),ptr(yhh),ptr(m6),n6,ptr(m7),n7,ptr(m8),n8,ptr(o6),ptr(o7),ptr(o8),ptr(og))
  dn = np.sqrt(o7[0]+25.); zd, zh, zdh, zhh = o7[1]/dn/(yd.std()+1e-8), o7[2]/dn/(yh.std()+1e-8), o7[3]/dn/(ydh.std()+1e-8), o7[4]/dn/(yhh.std()+1e-8)
  rc7, rs7, sn = np.zeros(n7, np.int32), [""]*n7, np.zeros(n7, bool)
  for c in range(16384):
    i = m7[c]
    if not sn[i]: sn[i]=True; rc7[i]=c; rs7[i]=_c2s(c,7)
  bad = lambda s: max(s.count(b) for b in "ACGT")>=6 or all(x in "AT" for x in s) or (max(s.count("A"),s.count("T"))>=5 and ("G" not in s or "C" not in s) and ("AAAAA" in s or "TTTTT" in s))
  sh5 = lambda a, b: any(t[i:i+5] in {a[j:j+5] for j in range(3)} for t in (b, b.translate(str.maketrans("ACGT","TGCA"))[::-1]) for i in range(3))
  bk = [(0,-(np.maximum(zd,zdh)-.45*zh),10),(1,-(np.maximum(zh,zhh)-.45*zd),10),(2,-.71*(zd+zh),6),(3,zd,6),(4,zh,6),
        (0,-zdh,14),(1,-zhh,14),(0,-zd,16),(1,-zh,16),(2,-.71*(zd+zh),8),(3,zd,5),(4,zh,5)]
  cids, cstrs, croles = [], [], []
  for rl, sc_v, qt in bk:
    ad = 0
    for i in np.argsort(sc_v):
      if o7[0,i]>=60 and not bad(rs7[i]) and not any(sh5(rs7[i],p) for p in cstrs):
        cids.append(int(i)); cstrs.append(rs7[i]); croles.append(rl); ad += 1
        if ad==qt: break
  seeds, roles = np.array([rc7[i] for i in cids[:N_PWM]], np.int32), np.array(croles[:N_PWM], np.int32); M = len(seeds)
  yds, yhs = yd/(yd.std()+1e-8), yh/(yh.std()+1e-8)
  rw = np.ascontiguousarray(np.column_stack([np.maximum(0.,yds-.3*yhs-.65),np.maximum(0.,yhs-.3*yds-.65),np.maximum(0.,.71*(yds+yhs)-.7),np.maximum(0.,-yds-.65),np.maximum(0.,-yhs-.65)]), np.float32)
  pbuf = np.zeros((M, 448))
  lib.build_pwms_c5(ptr(sc),ptr(rc),N,L,ptr(rw),ptr(roles),ptr(seeds),M,ptr(pbuf))
  bf = np.array([(seq_u8==b).mean() for b in range(4)]); bf /= bf.sum(); dp2 = (bf[:,None]*bf[None,:]).reshape(16)
  mw, dw, plbl, rnm = np.zeros((M,12,4), np.float32), np.zeros((M,11,16), np.float32), [], ["DevAct","HkAct","Pioneer","DevRep","HkRep"]
  for m in range(M):
    pm, bm, pd, bd = pbuf[m,:48].reshape(12,4), pbuf[m,48:96].reshape(12,4), pbuf[m,96:272].reshape(11,16), pbuf[m,272:].reshape(11,16)
    p1 = (pm+15*bf)/(pm+15*bf).sum(1,keepdims=True); b1 = .25*((bm+25*bf)/(bm+25*bf).sum(1,keepdims=True))+.75*bf
    lm = np.log(p1/b1); lm -= (lm*bf).sum(1,keepdims=True)
    p2 = (pd+24*dp2)/(pd+24*dp2).sum(1,keepdims=True); b2 = .25*((bd+32*dp2)/(bd+32*dp2).sum(1,keepdims=True))+.75*dp2
    cp = .35*(np.log(p2/np.maximum((p1[:-1,:,None]*p1[1:,None,:]).reshape(11,16),1e-8))-np.log(b2/np.maximum((b1[:-1,:,None]*b1[1:,None,:]).reshape(11,16),1e-8))); cp -= (cp*dp2).sum(1,keepdims=True)
    v = lm[0].copy()
    for j in range(11): v = np.max(v[:,None]+cp[j].reshape(4,4), 0) + lm[j+1]
    sf_v = 9.6/max(float(v.max()),1.); mw[m], dw[m] = lm*sf_v, cp*sf_v
    plbl.append(f"PWM{m:03d}_{rnm[roles[m]]}_{''.join('ACGT'[int(np.argmax(mw[m,j]))] for j in range(12))}")
  cd = np.arange(4096); bb = np.stack([(cd>>(2*(5-j)))&3 for j in range(6)], 1); dd = (bb[:,:-1]<<2)|bb[:,1:]
  lL, lR, lM = np.full((M,4097),-50.,np.float32), np.full((M,4097),-50.,np.float32), np.full((M,17),-50.,np.float32)
  lL[:,:4096] = sum(mw[:,j,bb[:,j]] for j in range(6))+sum(dw[:,j,dd[:,j]] for j in range(5))
  lR[:,:4096] = sum(mw[:,j+6,bb[:,j]] for j in range(6))+sum(dw[:,j+6,dd[:,j]] for j in range(5)); lM[:,:16] = dw[:,5,:]
  def ptop(sx, d1, d2, k, h1=None, h2=None):
    d0 = np.sqrt(sx+20.); z1, z2 = np.abs(d1)/d0/(yd.std()+1e-8), np.abs(d2)/d0/(yh.std()+1e-8)
    if h1 is not None: z1, z2 = np.maximum(z1,np.abs(h1)/d0/(ydh.std()+1e-8)), np.maximum(z2,np.abs(h2)/d0/(yhh.std()+1e-8))
    ch = list(dict.fromkeys(list(np.argsort(-z1)[:k//2])+list(np.argsort(-z2)[:k//2])))
    for j in np.argsort(-np.maximum(z1,z2)):
      if len(ch)>=k: break
      if int(j) not in ch: ch.append(int(j))
    return np.array(ch[:k], np.int32)
  t6z, t7, t8, ngc = ptop(o6[0],o6[1],o6[2],TOP_K6Z), ptop(o7[0],o7[1],o7[2],TOP_K7,o7[3],o7[4]), ptop(o8[0],o8[1],o8[2],TOP_K8), len(nmg)
  tgk = ptop(np.bincount(mg,og[0],ngc), np.bincount(mg,og[1],ngc), np.bincount(mg,og[2],ngc), TOP_GKM)
  def lmp(na, tp, mp): lt = np.full(na,-1,np.int32); lt[tp] = np.arange(len(tp),dtype=np.int32); return lt[mp]
  zn = ["Summit","Inner","MidTrough","OuterMid","Shoulder","Edge"]
  nm = ["max_AT_core","max_AT_flk","max_GC","polyAT4_c","polyAT8_c","polyAT4_f","tandem_AT","log_GAF_c","hill_GAF_c","log_GAF_f","hill_GAF_f","Grun4","ent3"]
  nm += [f"{p}_{z}" for p in ("GC","CpG","ATstep") for z in zn]+[f"di_{r}_{a}{b}" for r in ("core","trough","shld") for a in "ACGT" for b in "ACGT"]
  nm += ["CpG_OE_c","CpG_OE_g","GC_sum_tr","GC_shd_tr"]+[f"{q}_{r}" for r in rnm for q in ("max22","sec22","max45")]+["quench_Dev","quench_Hk","deadAT_Dev","deadAT_Hk","distinct_TF","TF_div"]
  b0 = len(nm); pen = [.15]*b0
  for ml in plbl: nm += [f"{ml}_{z}" for z in zn]+[f"{ml}_{q}" for q in ("weak","maxE","homo2","headTail","close4_6")]; pen += [.32]*6+[.28,.25,.35,.65,.40]
  b1 = len(nm)
  nm += [f"prox_{plbl[a][:12]}_{plbl[b][:12]}" for a in range(N_PROX) for b in range(a,N_PROX)]; pen += [1.]*406
  nm += [f"dist_{plbl[a][:12]}_{plbl[b][:12]}" for a in range(N_DIST) for b in range(a,N_DIST)]; pen += [1.]*300
  nm += [f"hel_{t}_{plbl[a][:11]}_{plbl[b][:11]}" for t in ("c","s") for a in range(N_HEL) for b in range(a,N_HEL)]+["het_prox","hel_in"]; pen += [1.4]*272+[.25,.35]
  b2 = len(nm)
  nm += [f"bm_{x}" for x in nm5]+[f"bm_{x}" for x in nm6]+[f"sum6_{nm6[i]}" for i in t6z]+[f"trg6_{nm6[i]}" for i in t6z]; pen += [1.]*len(nm5)+[1.8]*n6+[1.5]*len(t6z)+[1.8]*len(t6z); b3 = len(nm)
  nm += [f"sc_{nm7[i]}" for i in t7]+[f"sc_{nm8[i]}" for i in t8]+[f"sc_{nmg[i]}" for i in tgk]; pen += [2.1]*len(t7)+[2.4]*len(t8)+[1.5]*len(tgk); b4 = len(nm)
  return {"lib":lib,"lL":lL,"lM":lM,"lR":lR,"roles":roles,"M":M,"at5":at5,"m5":m5,"n5":len(nm5),"m6":m6,"n6":n6,"s6z":lmp(n6,t6z,m6),"k6z":len(t6z),
          "s7":lmp(n7,t7,m7),"k7":len(t7),"s8":lmp(n8,t8,m8),"k8":len(t8),"sg":lmp(ngc,tgk,mg),"names":nm,"pen":np.array(pen,np.float32),"D":b4,
          "subblock_slices":[(0,b0),(b0,b1),(b1,b2),(b2,b3),(b3,b4)],"zcache":{}}

def get_feature_names(st): return st["names"]
def get_feature_penalties(st): return st["pen"]

def _run(st, seq_u8, rc_u8, mode):
  N, L = seq_u8.shape; D = (st["M"]+24) if mode else st["D"]; ptr = lambda a: a.ctypes.data_as(ct.c_void_p)
  sc, rc, out = np.ascontiguousarray(seq_u8, np.uint8), np.ascontiguousarray(rc_u8, np.uint8), np.empty((N,D), np.float32)
  st["lib"].extract_c5(ptr(sc),ptr(rc),N,L,mode,ptr(st["lL"]),ptr(st["lM"]),ptr(st["lR"]),ptr(st["roles"]),st["M"],ptr(st["at5"]),
                       ptr(st["m5"]),st["n5"],ptr(st["m6"]),st["n6"],ptr(st["s6z"]),st["k6z"],ptr(st["s7"]),st["k7"],ptr(st["s8"]),st["k8"],ptr(st["sg"]),ptr(out),D)
  return out

def extract_batch(st, seq_u8, rc_u8, bit4, rc_bit4): return _run(st, seq_u8, rc_u8, 0)
def _get_z(st, s, r):
  k = (len(s), hashlib.blake2b(np.ascontiguousarray(s[:64]).tobytes()+np.ascontiguousarray(s[-64:]).tobytes(), digest_size=8).hexdigest())
  if k not in st["zcache"]:
    if len(st["zcache"])>=4: st["zcache"].clear()
    st["zcache"][k] = _run(st, s, r, 1)
  return st["zcache"][k]

def _s2c(s1, Z, zmu, zsd, M, aux=True):
  sd, sh = s1[:,0].astype(np.float32), s1[:,1].astype(np.float32)
  Zn = np.clip((Z-zmu)/zsd, -4.5, 4.5).astype(np.float32); TF, MC = Zn[:,:M], Zn[:,M:]
  cols = [sd[:,None], sh[:,None], (sd-sh)[:,None], Zn]
  for k in np.linspace(-1.8, 3.8, 15, dtype=np.float32):
    cols += [np.maximum(0.,sd-k)[:,None], np.maximum(0.,sh-k)[:,None], np.maximum(0.,k-sd)[:,None], np.maximum(0.,k-sh)[:,None]]
  if aux and s1.shape[1]>=20:
    S = np.clip(s1[:,:20].astype(np.float32), -8., 12.); iu = np.triu_indices(20)
    gd, gh = (1./(1.+np.exp(-np.clip(3.5*(S[:,2]-.30),-12.,12.)))).astype(np.float32), (1./(1.+np.exp(-np.clip(3.5*(S[:,3]-.25),-12.,12.)))).astype(np.float32)
    cols += [S[:,2:], S[:,iu[0]]*S[:,iu[1]]]+[np.maximum(0.,S[:,c]-q)[:,None] for c in (2,3) for q in (.15,.3,.45,.65)]+[np.maximum(0.,S[:,c]-q)[:,None] for c in (4,5) for q in (.2,.6,1.2,2.)]
  else:
    gd, gh = (1./(1.+np.exp(-np.clip(1.8*(sd-.2),-12.,12.)))).astype(np.float32), (1./(1.+np.exp(-np.clip(1.8*(sh-.2),-12.,12.)))).astype(np.float32)
  cols += [gd[:,None]*TF, gh[:,None]*TF]+[np.maximum(0.,v-k)[:,None]*TF for k in (.35,1.45) for v in (sd,sh)]+[np.maximum(0.,v-k)[:,None]*MC for k in (-.5,.1,.8,1.6,2.5) for v in (sd,sh)]
  E = np.hstack([TF[:,:min(36,M)], MC]); ie = np.triu_indices(E.shape[1]); cols.append(E[:,ie[0]]*E[:,ie[1]])
  return np.ascontiguousarray(np.hstack(cols), np.float32)

def _fits2(s1, Z, y, zmu, zsd, M, aux=True, cs=32768):
  N, Y = len(s1), y.astype(np.float64); sb = [0, N//2, N]; Gs, Hs, sxs, sys, ns = [None,None], [None,None], [None,None], [Y[sb[i]:sb[i+1]].sum(0) for i in range(2)], [sb[i+1]-sb[i] for i in range(2)]
  for q in range(2):
    for s in range(sb[q], sb[q+1], cs):
      e = min(s+cs, sb[q+1]); Ph = _s2c(s1[s:e], Z[s:e], zmu, zsd, M, aux)
      if Gs[q] is None: P = Ph.shape[1]; Gs[q], Hs[q], sxs[q] = np.zeros((P,P)), np.zeros((P,2)), np.zeros(P)
      Gs[q] += Ph.T@Ph; Hs[q] += (y[s:e].astype(np.float32).T@Ph).T; sxs[q] += Ph.sum(0, dtype=np.float64)
  Ga = .5*(Gs[0]+Gs[1]+(Gs[0]+Gs[1]).T); Ha, sxa, sya = Hs[0]+Hs[1], sxs[0]+sxs[1], sys[0]+sys[1]
  pen = np.ones(P, np.float32); pen[:min(63+M+24+(18 if aux else 0),P)]=.15; pen[max(0,P-1830):]=2.8; pen[max(0,P-2070-4*M):max(0,P-2070)]=2.2; lams=[.025,.08,.25,.75]
  def slv(G, H, sx, sy, nr, ls):
    mu, my = sx/nr, sy/nr; Gc = .5*(G+G.T-2.*nr*np.outer(mu,mu)); vr = np.diag(Gc)/nr; isd = np.where(vr>1e-7,1./np.sqrt(np.maximum(vr,1e-7)),0.)
    Gn, Hn, di = ((Gc*isd[:,None])*isd[None,:]).astype(np.float32), ((H-np.outer(mu,sy))*isd[:,None]).astype(np.float32), np.arange(P)
    bd, out = np.maximum(Gn[di,di].copy(), np.float32(0.)), {}
    for l in ls: Gn[di,di]=bd+np.float32(l*nr)*pen; Wr=(solve(Gn,Hn,assume_a="pos",check_finite=False).astype(np.float64)*isd[:,None]).astype(np.float32); out[l]=(Wr,(my-mu@Wr).astype(np.float32))
    return out
  mse = {l: np.zeros(2) for l in lams}
  for q in range(2):
    ms = slv(Gs[1-q], Hs[1-q], sxs[1-q], sys[1-q], ns[1-q], lams); Wc, bc = np.hstack([ms[l][0] for l in lams]), np.concatenate([ms[l][1] for l in lams])
    for s in range(sb[q], sb[q+1], cs):
      e = min(s+cs, sb[q+1]); pr = _s2c(s1[s:e], Z[s:e], zmu, zsd, M, aux)@Wc + bc
      for i, l in enumerate(lams): mse[l] += ((pr[:,2*i:2*i+2]-Y[s:e])**2).sum(0)
  bl = [min(lams, key=lambda l: mse[l][c]) for c in range(2)]; fm = slv(Ga, Ha, sxa, sya, N, sorted(set(bl)))
  return np.column_stack([fm[bl[0]][0][:,0], fm[bl[1]][0][:,1]]), np.array([fm[bl[0]][1][0], fm[bl[1]][1][1]], np.float32)

def fit_stage2(st, s1, s, r, b, rb, y):
  Z = _get_z(st, s, r); zmu, zsd = Z.mean(0,dtype=np.float64).astype(np.float32), np.maximum(Z.std(0,dtype=np.float64),1e-6).astype(np.float32)
  Wf, bf = _fits2(s1, Z, y, zmu, zsd, st["M"], True); res = {"zmu":zmu,"zsd":zsd,"M":st["M"],"Wf":Wf,"bf":bf,"W2":None,"b2":None}
  if len(s)>180000: res["_lz"] = (s1[:,:2].copy(), Z, y.copy())
  return res

def predict_stage2(s2, st, s1, s, r, b, rb, cs=16384):
  Z = _get_z(st, s, r); aux = s1.shape[1]>=20
  if not aux and s2["W2"] is None: a,b2,c = s2.pop("_lz"); s2["W2"],s2["b2"] = _fits2(a,b2,c,s2["zmu"],s2["zsd"],s2["M"],False)
  W, b0, out = (s2["Wf"],s2["bf"],np.empty((len(s1),2),np.float32)) if aux else (s2["W2"],s2["b2"],np.empty((len(s1),2),np.float32))
  for i in range(0, len(s1), cs): j = min(i+cs, len(s1)); out[i:j] = _s2c(s1[i:j], Z[i:j], s2["zmu"], s2["zsd"], s2["M"], aux)@W + b0
  return out
