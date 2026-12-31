// Procedural surfaces. No image textures: colour, roughness and relief are computed from the
// rest position of the hit (h.r), which stays glued to the skin while a mesh bends.
#pragma once
#include "device_math.h"
#include "shared.h"
enum Kind { PLAIN=0, FISH=1, SAND=2, WOOD=3, ROPE=4, CLOTH=5, SKIN=6, PLANKTON=7, NACRE=8, SHELL=9, ROCK=10, SEA=11, EYE=12, HULL=13, FOAM=14, WEED=15, GLASS=16, SNOW=17, BARK=18, LEAF=19, FRUIT=20, DUNE=21 };

struct Surf { f3 base; float rough, metal, spec, transl, trans, ior; f3 emit; float alpha; float wrap; };
struct Hit  { f3 p, n, g, r, e1, e2, r1, r2; float part; float user[4]; f3 wo; };

F float angle_of(f3 r){return atan2f(r.z,fabsf(r.y));}
F float scales(float x,float a,float fx,float fa){ // overlapping round scales, 0 at the rim
  float u=x*fx,v=a*fa; float row=floorf(v); u+=.5f*(((int)row)&1); float a1=fract(u)-.5f,b1=fract(v)-.5f; return sat(1.f-1.7f*sqrtf(a1*a1+b1*b1)+a1*.6f);}

// height used for relief; units are metres of the rest pose
F float relief(const Material&m,f3 r,float part){
  switch(m.kind){
    case FISH: if(part>1.5f)return 0; if(part>.5f){return .0007f*m.u[0]*sinf(r.x*m.u[3]+r.z*m.u[3]*.6f);} return .0009f*m.u[0]*scales(r.x,angle_of(r),m.u[1],m.u[2])*smooth(.36f,.28f,r.x);
    case SAND: {float w=r.x*5.2f+r.y*1.3f+2.2f*fbm(r*1.3f,3); float s=.5f+.5f*sinf(w*2.1f); return .018f*powf(s,1.5f)+.02f*fbm(r*3.f,3)+.0022f*noise(r*160.f);}
    case WOOD: {f3 q=v3(r.x*3.f,r.y*40.f,r.z*40.f); return .0011f*fbm(q,4);}
    case HULL: {float z=r.z/m.u[0]; float g=fabsf(fract(z)-.5f); float butt=fabsf(fract(r.x/m.u[1]+.37f*floorf(z))-.5f); return -.012f*smooth(.46f,.5f,g)-.008f*smooth(.497f,.5f,butt)+.0016f*fbm(v3(r.x*2.f,r.y*20.f,r.z*30.f),4);}
    case ROPE: return m.u[0]*fabsf(sinf(r.x*m.u[1]+r.y));   // r.x along, r.y angle around
    case CLOTH: return .0009f*m.u[0]*(sinf(r.x*m.u[1])*sinf(r.z*m.u[1])) + .0060f*m.u[2]*fbm(r*9.f,3);
    case SKIN: if(part>3.5f)return 0; return .0007f*fbm(r*130.f,2)+.0010f*fbm(r*40.f,2);
    case NACRE: return m.u[0]*(sinf(26.f*fbm(r*m.u[1],3))*.5f);
    case SHELL: {float d=sqrtf(r.x*r.x+r.y*r.y); return .0021f*m.u[0]*(fract(d*m.u[1]+1.7f*fbm(r*40.f,3))+1.2f*fbm(r*90.f,3));}
    case ROCK: {float2 c=cell(r*3.1f); return .06f*m.u[0]*(c.x)+.05f*m.u[0]*fbm(r*7.f,4);}
    case WEED: return .0012f*sinf(r.y*300.f);
    case FOAM: return .01f*noise(r*60.f);
    case BARK: return .0045f*m.u[0]*fbm(v3(r.x*18.f,r.y*18.f,r.z*150.f),4)+.0012f*m.u[0]*noise(v3(r.x*30.f,r.y*30.f,r.z*520.f)); // fibres run along z
    case LEAF: return .0006f*m.u[0]*sinf(r.y*m.u[1]);                    // r.y runs across the blade: fine veins
    case FRUIT: {float w=fbm(v3(r.x*m.u[1]*.35f,r.y*m.u[1],r.z*m.u[1]),3); float k=fabsf(w*2.f-.87f); return m.u[0]*(sat(k*3.2f)-.25f*noise(r*m.u[1]*7.f));} // creases along x
    case DUNE: {float w=r.x*.96f+r.y*.28f+.17f*fbm(r*2.6f,3)+.05f*fbm(r*9.f,2); float q=fract(w*m.u[1]); float s=q<.68f?q/.68f:(1-q)/.32f; s=s*s*(3-2*s);
      return (m.u[0]*s*(.55f+.9f*noise(r*1.9f))+.00016f*noise(r*2600.f)+.00010f*noise(r*5600.f));}
  } return 0;}

F void surface(const Material&m,const Hit&h,float time,Surf&s){
  s.base=V3(m.base);s.rough=m.rough;s.metal=m.metal;s.spec=m.spec;s.transl=m.transl;s.trans=m.trans;s.ior=m.ior;s.emit=V3(m.emit);s.alpha=1;s.wrap=0;
  f3 r=h.r; f3 b2=V3(m.base2);
  switch(m.kind){
  case FISH:{
    if(h.part>1.5f){ // eye ball: part 2, rest position is measured from the eye centre
      float d=sqrtf(r.x*r.x+r.z*r.z)/m.u[6]; s.metal=0;s.transl=0;s.rough=.05f;s.spec=1.4f;
      s.base = d<.52f? v3(.004f) : mix(v3(.75f,.68f,.42f),v3(.25f,.27f,.27f),smooth(.55f,.95f,d)); if(d>=.52f)s.metal=.55f; return; }
    float n=fbm(r*14.f+v3(h.user[0]*31.f),3);
    if(h.part>.5f){ // fins: thin membranes with rays
      float ray=.5f+.5f*sinf(r.x*m.u[3]+r.z*m.u[3]*.6f); s.base=mix(b2*1.5f,b2*2.4f+v3(.04f),ray*.35f+.4f*n); s.transl=.42f; s.metal=0; s.rough=.34f; return; }
    float back=smooth(-.05f,.62f,angle_of(r)+.22f*(n-.45f)); float belly=smooth(-.35f,-1.0f,angle_of(r));
    float sc=scales(r.x,angle_of(r),m.u[1],m.u[2]);
    f3 silver=V3(m.base); s.base=mix(silver,b2,back); s.base=mix(s.base,v3(.86f,.88f,.87f),belly*.7f);
    // narrow wavy bars on the flank (u[4] = strength, u[5] = how many)
    if(m.u[4]>0){ float w=r.x*m.u[5]+1.1f*sinf(r.z*46.f)+2.2f*noise(v3(r.x*11.f,r.z*9.f,h.user[0]*9.f)); float bar=smooth(.62f,.92f,.5f+.5f*sinf(w)); float zone=smooth(-.75f,-.2f,angle_of(r))*smooth(.30f,.2f,r.x)*smooth(-.47f,-.36f,r.x); s.base=mix(s.base,b2*.55f,bar*zone*m.u[4]); }
    s.base=s.base*(.8f+.3f*sc)*(.85f+.3f*n);
    s.metal=m.metal*(1-.55f*back)*(1-.5f*belly); s.rough=m.rough*(.8f+.5f*n)+.10f*(1-sc);
    if(h.part<-.5f){ s.base=v3(.32f,.10f,.09f); s.metal=0; s.rough=.35f; } // inside of the mouth
    // shimmer: silver plates split light slightly by view angle
    float c=fabsf(dot(h.wo,h.n)); s.base=s.base*mix(v3(1),v3(.75f)+hsv(.52f+.38f*c+.1f*n,.45f,1.f)*.5f,.55f*m.metal);
    }break;
  case SAND:{ float n=fbm(r*2.3f,4),g=noise(r*420.f); s.base=mix(V3(m.base),b2,smooth(.35f,.65f,n)); s.base=s.base*(.72f+.5f*g); if(noise(r*95.f)>.83f)s.base=mix(s.base,v3(.78f,.72f,.62f),.7f); }break;
  case WOOD:{ float g=fbm(v3(r.x*2.2f,r.y*26.f,r.z*26.f)+v3(h.user[0]*7.f),4); s.base=mix(V3(m.base),b2,smooth(.3f,.62f,g)); s.rough=m.rough*(.8f+.4f*g);}break;
  case HULL:{ float z=r.z/m.u[0]; float id=hash3((int)floorf(z),(int)floorf(r.x/m.u[1]+.37f*floorf(z)),3); float g=fbm(v3(r.x*2.f,r.y*18.f,r.z*28.f),4);
    s.base=mix(V3(m.base),b2,smooth(.3f,.65f,g)*.8f)*(.68f+.55f*id); float seam=fabsf(fract(z)-.5f); s.base=s.base*(1-.6f*smooth(.45f,.5f,seam));
    if(r.z<m.u[2]){ // limed underside of the hull, with weed near the waterline
      float w=fbm(r*3.f,4); s.base=mix(v3(.70f,.67f,.60f),v3(.36f,.38f,.30f),smooth(.35f,.7f,w)); s.rough=.75f; }
    float wet=smooth(m.u[2]+.45f,m.u[2]+.05f,r.z+.25f*(noise(r*2.5f)-.5f)); s.base=s.base*(1-.45f*wet); s.rough=mix(s.rough,.14f,wet*.8f);}break;
  case ROPE:{ float g=fabsf(sinf(r.x*m.u[1]+r.y)); s.base=mix(b2,V3(m.base),g)*(.8f+.4f*noise(v3(r.x*90.f,r.y*3.f,1.f))); }break;
  case CLOTH:{ float n=fbm(r*7.f,3); s.base=s.base*(.84f+.32f*n); if(m.u[3]>0){ // woven check of a head-cloth
      float a=smooth(.35f,.5f,fabsf(fract(r.x*m.u[3])-.5f)),b=smooth(.35f,.5f,fabsf(fract((r.z+r.y*.7f)*m.u[3])-.5f)); s.base=mix(s.base,b2,sat(a*.6f+b*.6f)); } s.wrap=.15f; }break;
  case SKIN:{ float n=fbm(r*22.f,3),f=fbm(r*160.f,2); s.base=mix(V3(m.base),b2,smooth(.3f,.7f,n)*.6f)*(.88f+.24f*f); s.wrap=.32f; 
      if(h.part>.5f&&h.part<1.5f){ s.base=mix(s.base,v3(.74f,.50f,.42f),.7f); s.rough=.22f; } // finger nails
      if(h.part<0){ float k=smooth(.25f,.75f,-h.part+.55f*(noise(v3(r.x*420.f,r.y*420.f,r.z*90.f))-.5f)); s.base=mix(s.base,v3(.020f,.016f,.013f),k); s.rough=mix(s.rough,.55f,k); s.wrap*=1-k; }
      if(h.part>3.5f){ float c=r.x; s.wrap=.1f; s.rough=.06f; s.base=c>.965f?v3(.005f):c>.86f?v3(.10f,.045f,.02f):v3(.62f,.58f,.55f); } }break; // hair
  case PLANKTON:{ // see-through living glass lit from behind: bright where the wall is seen edge-on
    float c=fabsf(dot(h.wo,h.n)); float edge=powf(1-c,m.u[0]); float n=fbm(r*m.u[1]+v3(h.user[0]*13.f),3);
    float body=sat(h.part); f3 col=mix(V3(m.base),b2,body); f3 iri=hsv(.55f+.35f*c+.25f*n+h.user[0],.45f,1.f);
    float grain=.35f+1.3f*powf(n,1.6f)+.5f*smooth(.55f,.75f,noise(r*m.u[1]*9.f)); col=mix(col*mix(v3(1),iri,.55f),col*grain,body);
    s.alpha=sat(m.u[2]+edge*(1-m.u[2])); s.base=col*mix(.8f,.75f,body); s.transl=.5f; s.rough=m.rough; s.spec=m.spec;
    s.emit=col*(m.u[3]*(edge*(1-.55f*body)+.16f*body*grain)); }break;
  case NACRE:{ float c=fabsf(dot(h.wo,h.n)); float n=fbm(r*m.u[1]*.5f,3); f3 iri=hsv(.86f+m.u[2]*c+m.u[3]*n,.42f,1.f);
    s.base=V3(m.base)*mix(v3(1),iri,m.u[4]); s.wrap=.25f; s.emit=s.emit*iri; }break;
  case SHELL:{ float d=sqrtf(r.x*r.x+r.y*r.y); float n=fbm(r*55.f,4),k=fract(d*m.u[1]+1.7f*fbm(r*40.f,3)); s.base=mix(V3(m.base),b2,smooth(.25f,.7f,n)); s.base=s.base*(.55f+.6f*k);
      if(n>.62f)s.base=mix(s.base,v3(.32f,.36f,.18f),.6f); }break;
  case ROCK:{ float n=fbm(r*4.f,4); float2 c=cell(r*3.1f); s.base=mix(V3(m.base),b2,smooth(.3f,.68f,n))*(.45f+.8f*sat(c.y-c.x)); float a=noise(r*11.f); if(a>.70f)s.base=mix(s.base,v3(.48f,.20f,.24f),.65f*smooth(.7f,.8f,a)); }break;
  case WEED:{ s.base=mix(V3(m.base),b2,fbm(r*18.f,2)); s.transl=.5f; }break;
  case FOAM:{ s.transl=.5f; s.wrap=.4f; }break;
  case BARK:{ float n=fbm(v3(r.x*18.f,r.y*18.f,r.z*150.f)+v3(h.user[0]*17.f),4),k=noise(v3(r.x*9.f,r.y*9.f,r.z*14.f)+v3(h.user[0]*5.f)); s.base=mix(V3(m.base),b2,smooth(.28f,.66f,n))*(.62f+.55f*k); }break;
  case LEAF:{ // user/part: how dry the blade is; r.x along it, r.y across it (-1..1)
    float dry=sat(h.part); float v=.5f+.5f*sinf(r.y*m.u[1]),n=noise(v3(r.x*31.f,r.y*3.f,h.user[0]*9.f)); f3 g=mix(V3(m.base),b2,.55f*n+.25f*v); s.base=mix(g,v3(.34f,.25f,.13f)*(.75f+.5f*n),dry);
    s.base=mix(s.base,v3(.42f,.40f,.16f),(1-smooth(.03f,.16f,fabsf(r.y)))*.45f*(1-dry)); s.transl=m.transl*(1-.4f*dry); s.rough=m.rough+.2f*dry; }break;
  case FRUIT:{ float n=fbm(r*m.u[1]*.8f+v3(h.user[0]*23.f),3),w=fbm(v3(r.x*m.u[1]*.35f,r.y*m.u[1],r.z*m.u[1]),3); float crease=1-sat(fabsf(w*2.f-.87f)*4.f); s.base=mix(V3(m.base),b2,sat(smooth(.35f,.65f,n)*.8f+(h.user[1])))*(1-.45f*crease*sat(m.u[0]*2500.f)); s.wrap=m.u[2]; s.rough=m.rough*(.8f+.5f*n);
    float bloom_=smooth(.5f,.75f,fbm(r*m.u[1]*2.3f+v3(3.f),3)); s.base=mix(s.base,v3(.62f,.52f,.45f),bloom_*m.u[3]); }break; // the pale dust on ripe skin
  case DUNE:{ float n=fbm(r*.55f,4),g=noise(r*2600.f),g2=noise(r*900.f),c=hash3((int)floorf(r.x*3300.f),(int)floorf(r.y*3300.f),7); s.base=mix(V3(m.base),b2,smooth(.32f,.68f,n))*(.80f+.26f*g+.16f*g2); if(c>.90f)s.base=mix(s.base,v3(.86f,.80f,.70f),.55f); else if(c<.05f)s.base=s.base*.45f; }break;
  case SNOW:{ s.alpha=m.u[0]*(.4f+.6f*noise(r*3.f)); s.transl=.5f; }break;
  }
}
