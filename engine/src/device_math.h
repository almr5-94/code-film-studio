#pragma once
#include <cuda_runtime.h>
#include <optix.h>
#include <cstdint>
#define F __forceinline__ __device__
#define V3(a) make_float3((a)[0],(a)[1],(a)[2])
typedef float3 f3;
F f3 v3(float a){return make_float3(a,a,a);} F f3 v3(float a,float b,float c){return make_float3(a,b,c);}
F f3 operator+(f3 a,f3 b){return v3(a.x+b.x,a.y+b.y,a.z+b.z);} F f3 operator-(f3 a,f3 b){return v3(a.x-b.x,a.y-b.y,a.z-b.z);}
F f3 operator*(f3 a,f3 b){return v3(a.x*b.x,a.y*b.y,a.z*b.z);} F f3 operator*(f3 a,float s){return v3(a.x*s,a.y*s,a.z*s);}
F f3 operator*(float s,f3 a){return a*s;} F f3 operator/(f3 a,float s){return a*(1.f/s);} F f3 operator/(f3 a,f3 b){return v3(a.x/b.x,a.y/b.y,a.z/b.z);}
F f3 operator-(f3 a){return v3(-a.x,-a.y,-a.z);} F void operator+=(f3&a,f3 b){a=a+b;} F void operator*=(f3&a,f3 b){a=a*b;} F void operator*=(f3&a,float b){a=a*b;}
F float dot(f3 a,f3 b){return a.x*b.x+a.y*b.y+a.z*b.z;} F f3 cross(f3 a,f3 b){return v3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
F float len(f3 a){return sqrtf(dot(a,a));} F f3 unit(f3 a){return a/fmaxf(len(a),1e-20f);}
F float clampf(float x,float a,float b){return fminf(fmaxf(x,a),b);} F float sat(float x){return clampf(x,0.f,1.f);}
F float mix(float a,float b,float t){return a+(b-a)*t;} F f3 mix(f3 a,f3 b,float t){return a+(b-a)*t;}
F float smooth(float a,float b,float x){float t=sat((x-a)/(b-a));return t*t*(3-2*t);}
F f3 exp3(f3 a){return v3(expf(a.x),expf(a.y),expf(a.z));} F float maxc(f3 a){return fmaxf(a.x,fmaxf(a.y,a.z));}
F f3 reflect(f3 d,f3 n){return d-n*(2*dot(d,n));} F float fract(float x){return x-floorf(x);}
F float lum(f3 c){return .2126f*c.x+.7152f*c.y+.0722f*c.z;}

struct Rng{ uint32_t s; F float next(){ s=s*747796405u+2891336453u; uint32_t w=((s>>((s>>28)+4))^s)*277803737u; w=(w>>22)^w; return (w>>8)*(1.f/16777216.f);} };
F uint32_t hashu(uint32_t x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;return x;}

F float hash3(int x,int y,int z){return (hashu(x*73856093u^hashu(y*19349663u^hashu(z*83492791u)))&0xffffff)*(1.f/16777216.f);}
F float noise(f3 p){ // smooth value noise, 0..1
  int x=floorf(p.x),y=floorf(p.y),z=floorf(p.z); f3 f=v3(p.x-x,p.y-y,p.z-z);
  f=v3(f.x*f.x*(3-2*f.x),f.y*f.y*(3-2*f.y),f.z*f.z*(3-2*f.z));
  float a=mix(mix(hash3(x,y,z),hash3(x+1,y,z),f.x),mix(hash3(x,y+1,z),hash3(x+1,y+1,z),f.x),f.y);
  float b=mix(mix(hash3(x,y,z+1),hash3(x+1,y,z+1),f.x),mix(hash3(x,y+1,z+1),hash3(x+1,y+1,z+1),f.x),f.y);
  return mix(a,b,f.z);}
F float fbm(f3 p,int o){float s=0,a=.5f;for(int i=0;i<o;i++){s+=a*noise(p);p=p*2.03f+v3(17.1f,9.2f,5.7f);a*=.5f;}return s;}
F float2 cell(f3 p){ // distance to nearest and second-nearest cell point
  int X=floorf(p.x),Y=floorf(p.y),Z=floorf(p.z); float a=9,b=9;
  for(int i=-1;i<2;i++)for(int j=-1;j<2;j++)for(int k=-1;k<2;k++){int x=X+i,y=Y+j,z=Z+k;
    f3 q=v3(x+hash3(x,y,z),y+hash3(x+91,y,z),z+hash3(x,y+57,z))-p; float d=dot(q,q); if(d<a){b=a;a=d;}else if(d<b)b=d;}
  return make_float2(sqrtf(a),sqrtf(b));}
F void frame(f3 n,f3&t,f3&b){float s=copysignf(1.f,n.z),a=-1.f/(s+n.z),c=n.x*n.y*a;t=v3(1+s*n.x*n.x*a,s*c,-s*n.x);b=v3(c,s+n.y*n.y*a,-n.y);}
F f3 hsv(float h,float s,float v){f3 k=v3(fabsf(fract(h)*6-3)-1,2-fabsf(fract(h)*6-2),2-fabsf(fract(h)*6-4));return v*mix(v3(1),v3(sat(k.x),sat(k.y),sat(k.z)),s);}
