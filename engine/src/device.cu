// Path tracer. One ray-generation program holds the whole integrator; hits only report where they landed.
#include "surfaces.h"
extern "C" { __constant__ Params P; }
#define SC P.s
struct Raw { float t,u,v; uint32_t inst,prim; };

extern "C" __global__ void __closesthit__ch(){ float2 b=optixGetTriangleBarycentrics();
  optixSetPayload_0(__float_as_uint(optixGetRayTmax()));optixSetPayload_1(__float_as_uint(b.x));optixSetPayload_2(__float_as_uint(b.y));
  optixSetPayload_3(optixGetInstanceId());optixSetPayload_4(optixGetPrimitiveIndex());}
extern "C" __global__ void __miss__ms(){optixSetPayload_0(__float_as_uint(-1.f));}

F Raw trace(f3 o,f3 d,float tmin,float tmax,uint32_t mask){uint32_t a=0,b=0,c=0,e=0,f=0;
  optixTrace((OptixTraversableHandle)P.handle,o,d,tmin,tmax,0,OptixVisibilityMask(mask),OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,a,b,c,e,f);
  Raw r;r.t=__uint_as_float(a);r.u=__uint_as_float(b);r.v=__uint_as_float(c);r.inst=e;r.prim=f;return r;}
F bool blocked(f3 o,f3 d,float tmin,float tmax){uint32_t a=__float_as_uint(1.f),b=0,c=0,e=0,f=0;
  optixTrace((OptixTraversableHandle)P.handle,o,d,tmin,tmax,0,OptixVisibilityMask(1),OPTIX_RAY_FLAG_DISABLE_ANYHIT|OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT|OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,0,1,0,a,b,c,e,f);
  return __uint_as_float(a)>0;}

F float4 seaTex(float x,float y){ // two copies at different sizes and angles hide the tiling
  float4 a=tex2D<float4>((cudaTextureObject_t)P.tex_sea,x/SC.sea_tile,y/SC.sea_tile); return a;}
F f3 seaNormal(f3 p,float dist){ float4 a=seaTex(p.x,p.y); float k=2.7f; float c=.8f,s=.6f; float X=(c*p.x-s*p.y)*k,Y=(s*p.x+c*p.y)*k; float4 b=seaTex(X+3.1f,Y+7.7f);
  float bx=c*b.y+s*b.z,by=-s*b.y+c*b.z; float f=1.f/(1.f+dist*.010f); return unit(v3(-(a.y+.55f*bx)*mix(.35f,1.f,f),-(a.z+.55f*by)*mix(.35f,1.f,f),1.f));}

F f3 starlight(f3 d){ f3 q=d*190.f; int x=floorf(q.x),y=floorf(q.y),z=floorf(q.z); float h=hash3(x,y,z); f3 o=v3(.3f+.4f*hash3(x+7,y,z),.3f+.4f*hash3(x,y+7,z),.3f+.4f*hash3(x,y,z+7)); f3 f=v3(q.x-x,q.y-y,q.z-z)-o;
  float bq=(d.x*.55f+d.y*.35f-d.z*.42f)/.20f,band=expf(-bq*bq); float near_=1-smooth(.05f,.22f,len(f)); float on=h>.985f-.02f*band? powf(hash3(x+3,y+5,z+9),6.f)*9.f+.35f:0.f;
  return mix(v3(.72f,.82f,1.f),v3(1.f,.86f,.68f),hash3(z,x,y))*(near_*on)+v3(.10f,.105f,.14f)*(band*fbm(d*7.f,5)*.55f); }
F f3 sky(f3 d,bool cam){
  if(SC.bg_mode==1){ if(cam){float g=sat(.5f+.5f*d.z);return mix(V3(SC.bg0),V3(SC.bg1),g);}
    // dark-field condenser: light arrives as a ring from behind the subject
    float c=dot(d,V3(SC.cam_z)); float ring=expf(-powf((c-.55f)/.22f,2.f)); return (V3(SC.sun_c)*ring*SC.ring)+V3(SC.ground)*(.5f+.5f*d.z)+mix(V3(SC.bg0),V3(SC.bg1),sat(.5f+.5f*d.z)); }
  if(SC.bg_mode==2){ float g=sat(.5f+.5f*d.z); if(cam) return mix(V3(SC.bg0),V3(SC.bg1),g); return mix(V3(SC.ground),V3(SC.zenith),g)+V3(SC.horizon)*powf(1-fabsf(d.z),6.f);}
  f3 sd=V3(SC.sun_d); float z=fmaxf(d.z,0.f); float mu=dot(d,sd);
  f3 c=mix(V3(SC.horizon),V3(SC.zenith),1-expf(-z*3.6f)); 
  f3 sc=V3(SC.sun_c); c+=sc*(SC.glow*(.020f*powf(sat(mu),8.f)+.055f*powf(sat(mu),64.f)+.16f*powf(sat(mu),700.f)));
  if(SC.clouds>0&&d.z>.008f){ f3 q=v3(d.x/(d.z+.11f)*1.1f+SC.time*.006f,d.y/(d.z+.11f)*2.6f,.3f); float n=fbm(q,6); float k=smooth(.50f,.78f,n)*SC.clouds*smooth(.008f,.10f,d.z); f3 lit=mix(V3(SC.horizon)*1.05f,sc*.16f+V3(SC.horizon)*.6f,sat(mu*.6f+.3f)); c=mix(c,lit,k*.75f);}
  if(d.z<0) c=mix(c,V3(SC.ground),smooth(0.f,-.15f,d.z));
  if(SC.stars>0&&d.z>0) c+=starlight(d)*(SC.stars*smooth(0.f,.18f,d.z));
  return c;}
F f3 airlight(f3 d){ float mu=sat(dot(d,V3(SC.sun_d))); return V3(SC.horizon)+V3(SC.sun_c)*(SC.glow*(.020f*powf(mu,8.f)+.03f*powf(mu,64.f))); } // what far-off dust sends back
F f3 sunDisc(f3 d){ float c=dot(d,V3(SC.sun_d)); float cs=cosf(SC.sun_size); return c>cs? V3(SC.sun_c)*(1.f/(6.2831853f*(1-cs))):v3(0.f);}

F bool under(f3 p){return SC.water&&p.z<SC.sea_z+seaTex(p.x,p.y).x;}
F f3 sunWaterDir(){f3 s=V3(SC.sun_d);float k=1/1.333f;float h=sqrtf(fmaxf(0.f,s.x*s.x+s.y*s.y));float sn=h*k;float cz=sqrtf(1-sn*sn);return h>1e-5f? v3(s.x/h*sn,s.y/h*sn,cz):v3(0,0,1);}
F float causticAt(f3 p,f3 sd){ float depth=fmaxf(SC.sea_z-p.z,0.f); float2 q=make_float2(p.x+sd.x/sd.z*depth,p.y+sd.y/sd.z*depth);
  float4 c=tex2D<float4>((cudaTextureObject_t)P.tex_caustic,q.x/SC.caustic_tile,q.y/SC.caustic_tile);
  float l=clampf(log2f(fmaxf(depth,.5f))-.0f,0.f,3.999f); float v= l<1? mix(1.f,c.x,l): l<2? mix(c.x,c.y,l-1): l<3? mix(c.y,c.z,l-2): mix(c.z,c.w,fminf(l-3,1.f)); return v;}
F f3 sigT(){return V3(SC.sig_a)+V3(SC.sig_s);}
// sunlight that reaches a point under water (without occluders)
F f3 sunUnder(f3 p,f3 sd,float gain){ float depth=fmaxf(SC.sea_z-p.z,0.f); float c=causticAt(p,sd); c=mix(1.f,powf(c,gain),SC.caustic); return V3(SC.sun_c)*exp3(-(V3(SC.sig_a)+V3(SC.sig_s)*.35f)*(depth/sd.z))*(c*.93f);}
F float phase(float c){float g=SC.hg;return .0795775f*(1-g*g)/powf(fmaxf(1+g*g-2*g*c,1e-4f),1.5f);}

// light scattered towards the eye along a segment of water
F f3 inscatter(f3 o,f3 d,float t,Rng&r,int steps,bool shadow){
  f3 st=sigT(),ss=V3(SC.sig_s),sd=sunWaterDir(); float sm=(st.x+st.y+st.z)/3.f; float T=1-expf(-sm*fminf(t,400.f)); f3 L=v3(0); float ph=phase(dot(d,sd));
  f3 amb=(V3(SC.zenith)*.6f+V3(SC.horizon)*.4f+V3(SC.sun_c)*.018f);
  for(int i=0;i<steps;i++){ float u=(i+r.next())/steps*T; float x=-logf(1-u)/sm; float pdf=sm*(1-u)/T; f3 p=o+d*x; f3 tr=exp3(-st*x)/pdf; float depth=fmaxf(SC.sea_z-p.z,0.f);
    f3 a=amb*exp3(-(V3(SC.sig_a)+ss*.25f)*depth*1.15f)*(.0795775f*3.2f)*SC.fog_gain; f3 s=v3(0);
    if(depth>0){ if(!shadow||!blocked(p,sd,1e-3f,depth/sd.z+3.f)) s=sunUnder(p,sd,SC.ray_gain)*ph; }
    L+=tr*ss*(a+s); }
  return L/(float)steps;}

F void getHit(const Raw&w,f3 d,Hit&h,const Material*&m){
  const InstDev&I=((InstDev*)P.inst)[w.inst]; const MeshDev&M=((MeshDev*)P.mesh)[I.mesh]; m=&((Material*)P.mats)[I.mat];
  uint3 t=((uint3*)M.idx)[w.prim]; f3*V=(f3*)M.pos,*N=(f3*)M.nrm; float4*R=(float4*)M.rest; float a=1-w.u-w.v;
  OptixTraversableHandle ih=optixGetInstanceTraversableFromIAS((OptixTraversableHandle)P.handle,w.inst); const float4*T=optixGetInstanceTransformFromHandle(ih); const float4*Ti=optixGetInstanceInverseTransformFromHandle(ih);
  auto pt=[&](f3 p){return v3(T[0].x*p.x+T[0].y*p.y+T[0].z*p.z+T[0].w,T[1].x*p.x+T[1].y*p.y+T[1].z*p.z+T[1].w,T[2].x*p.x+T[2].y*p.y+T[2].z*p.z+T[2].w);};
  auto nt=[&](f3 n){return v3(Ti[0].x*n.x+Ti[1].x*n.y+Ti[2].x*n.z,Ti[0].y*n.x+Ti[1].y*n.y+Ti[2].y*n.z,Ti[0].z*n.x+Ti[1].z*n.y+Ti[2].z*n.z);};
  f3 p0=pt(V[t.x]),p1=pt(V[t.y]),p2=pt(V[t.z]); h.p=p0*a+p1*w.u+p2*w.v; h.e1=p1-p0;h.e2=p2-p0; h.g=unit(cross(h.e1,h.e2)); h.n=unit(nt(N[t.x]*a+N[t.y]*w.u+N[t.z]*w.v));
  float4 r0=R[t.x],r1=R[t.y],r2=R[t.z]; f3 q0=v3(r0.x,r0.y,r0.z),q1=v3(r1.x,r1.y,r1.z),q2=v3(r2.x,r2.y,r2.z); h.r=q0*a+q1*w.u+q2*w.v; h.r1=q1-q0;h.r2=q2-q0; h.part=r0.w*a+r1.w*w.u+r2.w*w.v;
  for(int i=0;i<4;i++)h.user[i]=I.user[i]; h.wo=-d; if(dot(h.g,h.n)<0)h.g=-h.g; }
F void bump(const Material&m,Hit&h){ // relief from the height function, exact under any deformation
  float l=fmaxf(fmaxf(len(h.r1),len(h.r2)),1e-9f); float k=fminf(.0008f/l,.5f); if(m.kind==SAND||m.kind==ROCK)k=fminf(.004f/l,.5f); if(m.kind==ROPE)k=.02f; if(m.kind==DUNE)k=fminf(.0003f/l,.5f);
  float a=relief(m,h.r,h.part); float du=(relief(m,h.r+h.r1*k,h.part)-a)/k,dv=(relief(m,h.r+h.r2*k,h.part)-a)/k;
  f3 c1=cross(h.e2,h.n),c2=cross(h.n,h.e1); float det=dot(h.e1,c1); if(fabsf(det)<1e-20f)return; f3 g=(c1*du+c2*dv)/det; float gl=len(g); if(gl>1.5f)g=g*(1.5f/gl); h.n=unit(h.n-g);}

F float D_ggx(float nh,float a){float q=nh*nh*(a*a-1)+1;return a*a/(3.14159265f*q*q);} F float G1(float nv,float a){return 2*nv/(nv+sqrtf(a*a+(1-a*a)*nv*nv));}
F f3 fres(f3 f0,float c){float k=powf(1-sat(c),5.f);return f0+(v3(1)-f0)*k;}
F f3 evalBsdf(const Surf&s,f3 n,f3 wo,f3 wi){ // cosine included
  float nl=dot(n,wi),nv=fmaxf(dot(n,wo),1e-3f); f3 f0=mix(v3(.04f*s.spec),s.base,s.metal); f3 dif=s.base*((1-s.metal)*.31830989f);
  float w=s.wrap; f3 L=v3(0); float dl=fmaxf((nl+w)/((1+w)*(1+w)),0.f); if(w>0){f3 tint=mix(v3(1.f,.62f,.5f),v3(1),sat(nl*2.f)); L+=dif*tint*dl*(1-s.transl);} else L+=dif*fmaxf(nl,0.f)*(1-s.transl);
  if(nl<0) return L+dif*(-nl*s.transl);
  L+=dif*(nl*s.transl*.5f);
  f3 h=unit(wo+wi); float a=fmaxf(s.rough*s.rough,.0016f); f3 f=fres(f0,dot(wo,h)); L+=f*(D_ggx(sat(dot(n,h)),a)*G1(nv,a)*G1(nl,a)/(4*nv)); return L;}

extern "C" __global__ void __raygen__rg(){
  uint3 px=optixGetLaunchIndex(); uint32_t pi=px.y*P.w+px.x; f3 sum=v3(0),alb=v3(0),nrm=v3(0);
  f3 O=V3(SC.cam_o),CX=V3(SC.cam_x),CY=V3(SC.cam_y),CZ=V3(SC.cam_z),SD=V3(SC.sun_d); f3 swd=sunWaterDir();
  for(int si=0;si<P.spp;si++){
    Rng r; r.s=hashu(pi^hashu((uint32_t)(P.first+si)*9781u+(uint32_t)P.seed*6271u)); r.next();
    float fx=r.next()+r.next()-1.f,fy=r.next()+r.next()-1.f; // tent filter
    float x=((px.x+.5f+fx)/P.w*2-1)*SC.tan_half*SC.aspect,y=(1-(px.y+.5f+fy)/P.h*2)*SC.tan_half; f3 d=unit(CZ+CX*x+CY*y),o=O;
    if(SC.lens>0){ f3 f=O+d*(SC.focus/dot(d,CZ)); float a=6.2831853f*r.next(),q=SC.lens*sqrtf(r.next()); o=O+CX*(q*cosf(a))+CY*(q*sinf(a)); d=unit(f-o);}
    f3 L=v3(0),T=v3(1); bool wet=under(o); bool cam=true,specular=true,got=false; int through=0; f3 A=v3(0),NN=v3(0); float path=0;
    for(int b=0;b<SC.max_bounce;b++){
      Raw w=trace(o,d,cam&&path==0?1e-4f*fmaxf(SC.focus,.01f):0.f,1e7f,3); float t=w.t>0?w.t:1e6f;
      if(wet){ L+=T*inscatter(o,d,t,r,b==0?SC.vol_steps:1,b==0||specular); T*=exp3(-sigT()*fminf(t,2000.f)); }
      else if(SC.haze>0&&w.t>0){ float a=expf(-SC.haze*w.t); L+=T*airlight(d)*(1-a); T*=a; }
      if(w.t<0){ if(!wet){ f3 k=sky(d,cam); if(specular&&SC.bg_mode==0)k+=sunDisc(d)*(cam?.02f:1.f); f3 c=T*k; if(!cam){float m=maxc(c);if(m>SC.clamp_)c=c*(SC.clamp_/m);} L+=c;} if(!got){A=wet?v3(.5f):v3(sat(lum(sky(d,cam))));NN=v3(0);got=true;} break; }
      Hit h; const Material*m; getHit(w,d,h,m); path+=t; Surf s; float eps=1e-5f*fmaxf(fminf(1.f,path*.2f),maxc(v3(fabsf(h.p.x),fabsf(h.p.y),fabsf(h.p.z))))+2e-5f*len(h.e1);
      bool front=dot(h.g,h.wo)>0; f3 G=front?h.g:-h.g;
      if(m->kind==SEA){ // the sea surface: reflect or refract, and swap between air and water
        f3 n=seaNormal(h.p,path); if(dot(n,h.wo)*(front?1:-1)<.02f) n=unit(n+h.wo*((front?1:-1)*(.02f-dot(n,h.wo)*(front?1.f:-1.f)))); if(!front)n=-n;
        float eta=front?1/1.333f:1.333f; float c=sat(dot(n,h.wo)); float k=1-eta*eta*(1-c*c); float f0=.0204f; float Fr= k<0?1.f:(front? f0+(1-f0)*powf(1-c,5.f) : f0+(1-f0)*powf(1-sqrtf(fmaxf(k,0.f)),5.f));
        float foam=sat(seaTex(h.p.x,h.p.y).w*SC.sea_foam*(.4f+1.2f*fbm(v3(h.p.x*3.f,h.p.y*3.f,SC.time*.3f),4))); 
        if(!got){A=mix(v3(.35f),v3(.9f),foam);NN=n;got=true;}
        if(front&&r.next()<foam){ f3 bc=v3(.86f,.89f,.90f); float nl=sat(dot(n,SD)); if(nl>0&&!blocked(h.p+h.g*eps*4,SD,0,1e6f))L+=T*bc*V3(SC.sun_c)*(nl*.3183f); T*=bc; f3 tt,bb;frame(n,tt,bb);float a=6.2831853f*r.next(),q=r.next();d=unit(tt*(cosf(a)*sqrtf(q))+bb*(sinf(a)*sqrtf(q))+n*sqrtf(1-q));o=h.p+G*eps;specular=false;cam=false;continue; }
        // widen the mirror a little with distance so far waves do not sparkle as noise
        float ro=.02f+.10f*sat(path/160.f); f3 jn=unit(n+v3(r.next()-.5f,r.next()-.5f,0)*ro);
        if(r.next()<Fr){ d=reflect(d,jn); if(dot(d,G)<=0)d=reflect(d,G); if(front&&d.z<.01f)d=unit(v3(d.x,d.y,.01f+fabsf(d.z)*.2f)); o=h.p+G*eps; }
        else { d=unit(d*eta+n*(eta*c-sqrtf(fmaxf(k,0.f)))); o=h.p-G*eps; wet=front; }
        cam=false; specular=true; if(b>0||true)through++; if(through<6)b--; continue; }
      if(!front)h.n=dot(h.n,h.wo)<0?-h.n:h.n; bump(*m,h); surface(*m,h,SC.time,s); if(dot(h.n,h.wo)<.01f)h.n=unit(h.n+h.wo*(.02f-dot(h.n,h.wo)));
      if(s.alpha<1){ // living glass and drifting specks: most rays pass straight through
        if(r.next()>s.alpha){ L+=T*s.emit*.5f; o=h.p-G*eps*2; if(++through<28)b--; continue; } }
      if(!got){A=s.trans>.5f?v3(1):s.base;NN=h.n;got=true;}
      L+=T*s.emit;
      if(s.trans>.5f){ // clear solid
        float eo=wet?1.333f:1.f; float eta=front?eo/s.ior:s.ior/eo; f3 n=h.n; float c=sat(dot(n,h.wo)),k=1-eta*eta*(1-c*c); float r0=(1-eta)/(1+eta);r0*=r0; float cc=front?c:sqrtf(fmaxf(k,0.f)); float Fr=k<0?1.f:r0+(1-r0)*powf(1-cc,5.f);
        if(r.next()<Fr){d=reflect(d,n);if(dot(d,G)<0)d=reflect(d,G);o=h.p+G*eps;}else{d=unit(d*eta+n*(eta*c-sqrtf(k)));o=h.p-G*eps;T*=mix(v3(1),s.base,.5f);} specular=true;cam=false; if(++through<10)b--; continue; }
      // direct light: sun
      f3 po=h.p+G*eps, pi2=h.p-G*eps; f3 n=h.n;
      { f3 ld=wet?swd:SD; f3 tt,bb;frame(ld,tt,bb);float a=6.2831853f*r.next(),q=sqrtf(r.next())*SC.sun_size; ld=unit(ld+tt*(q*cosf(a))+bb*(q*sinf(a)));
        f3 li=wet?sunUnder(h.p,swd,1.f):(SC.bg_mode==1?v3(0):V3(SC.sun_c)); if(maxc(li)>0){ f3 f=evalBsdf(s,n,h.wo,ld); if(maxc(f)>0){ bool side=dot(ld,G)>0; if(side||s.transl>0||s.wrap>0){ float dist=wet?fmaxf(SC.sea_z-h.p.z,0.f)/swd.z+3.f:1e6f; if(!blocked(side?po:(s.transl>0?pi2:po),ld,0,dist)){f3 c=T*f*li; float mm=maxc(c); if(b>0&&mm>SC.clamp_)c=c*(SC.clamp_/mm); L+=c;} } } } }
      if(SC.n_lights>0){ int i=min((int)(r.next()*SC.n_lights),SC.n_lights-1); const Light&l=SC.lights[i]; f3 q=V3(l.p); float z=1-2*r.next(),a=6.2831853f*r.next(),k=sqrtf(fmaxf(0.f,1-z*z)); q=q+v3(k*cosf(a),k*sinf(a),z)*l.r; f3 ld=q-h.p; float D=len(ld);ld=ld/D;
        f3 f=evalBsdf(s,n,h.wo,ld); if(maxc(f)>0){ bool side=dot(ld,G)>0; if((side||s.transl>0)&&!blocked(side?po:pi2,ld,0,D*.999f)){ f3 c=T*f*V3(l.c)*(SC.n_lights/(D*D+l.r*l.r)); if(wet)c*=exp3(-sigT()*D); float mm=maxc(c); if(b>0&&mm>SC.clamp_)c=c*(SC.clamp_/mm); L+=c;} } }
      // next direction
      f3 f0=mix(v3(.04f*s.spec),s.base,s.metal); f3 Fv=fres(f0,dot(n,h.wo)); float ps=clampf(lum(Fv)/(lum(Fv)+lum(s.base)*(1-s.metal)+1e-4f),.08f,.98f); f3 tt,bb;frame(n,tt,bb);
      if(r.next()<ps){ float a=fmaxf(s.rough*s.rough,.0016f); f3 v=unit(v3(a*dot(h.wo,tt),a*dot(h.wo,bb),dot(h.wo,n))); float l2=v.x*v.x+v.y*v.y; f3 t1=l2>1e-9f?v3(-v.y,v.x,0)/sqrtf(l2):v3(1,0,0),t2=cross(v,t1); float q=sqrtf(r.next()),ph=6.2831853f*r.next(),p1=q*cosf(ph),p2=q*sinf(ph),k=.5f*(1+v.z); p2=(1-k)*sqrtf(1-p1*p1)+k*p2;
        f3 hh=t1*p1+t2*p2+v*sqrtf(fmaxf(0.f,1-p1*p1-p2*p2)); hh=unit(v3(a*hh.x,a*hh.y,fmaxf(hh.z,1e-6f))); f3 H=tt*hh.x+bb*hh.y+n*hh.z; d=reflect(-h.wo,H); float nl=dot(n,d); if(nl<=0||dot(d,G)<=0)break; T*=fres(f0,dot(h.wo,H))*(G1(nl,a)/ps); o=po; specular=s.rough<.12f; }
      else { float a=6.2831853f*r.next(),q=r.next(); f3 dd=unit(tt*(cosf(a)*sqrtf(q))+bb*(sinf(a)*sqrtf(q))+n*sqrtf(1-q)); bool thru=r.next()<s.transl*.5f; if(thru){dd=dd-n*(2*dot(dd,n));o=pi2;}else{ if(dot(dd,G)<=0)break; o=po;} T*=s.base*((1-s.metal)/(1-ps)); d=dd; specular=false; }
      cam=false; if(b>1){float q=clampf(maxc(T),.05f,.97f);if(r.next()>q)break;T=T/q;}
    }
    if(!(L.x>=0&&L.y>=0&&L.z>=0&&L.x<1e8f&&L.y<1e8f&&L.z<1e8f))L=v3(0); sum+=L; alb+=A; nrm+=NN;
  }
  float4*C=(float4*)P.accum,*AL=(float4*)P.albedo,*N=(float4*)P.normal; C[pi].x+=sum.x;C[pi].y+=sum.y;C[pi].z+=sum.z;C[pi].w+=P.spp;
  AL[pi].x+=alb.x;AL[pi].y+=alb.y;AL[pi].z+=alb.z; f3 nc=v3(dot(nrm,CX),dot(nrm,CY),-dot(nrm,CZ)); N[pi].x+=nc.x;N[pi].y+=nc.y;N[pi].z+=nc.z;
}
