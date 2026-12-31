// Host side: owns the GPU context, meshes, acceleration structures, the pipeline and the denoiser.
#include <cuda_runtime.h>
#include <cuda.h>
#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <cstring>
#include <stdexcept>
#include "shared.h"
static std::string g_err; static char g_log[8192]; static size_t g_ln;
#define CU(x) do{cudaError_t e=(x);if(e!=cudaSuccess)throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(e));}while(0)
#define OX(x) do{g_ln=sizeof(g_log);OptixResult e=(x);if(e!=OPTIX_SUCCESS)throw std::runtime_error(std::string(#x)+": "+optixGetErrorName(e)+"\n"+g_log);}while(0)
struct Buf{ void*p=0; size_t n=0; void need(size_t k){ if(k>n){ if(p)cudaFree(p); n=k+k/4+256; CU(cudaMalloc(&p,n)); } } void put(const void*s,size_t k){need(k);if(k)CU(cudaMemcpy(p,s,k,cudaMemcpyHostToDevice));} CUdeviceptr d()const{return (CUdeviceptr)p;} };
struct Mesh{ Buf pos,nrm,rest,idx,gas; int nv=0,nt=0; OptixTraversableHandle h=0; bool ok=false; };
struct Tex{ cudaArray_t a=0; cudaTextureObject_t t=0; int w=0,h=0; };
template<class T> struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Rec{ char head[OPTIX_SBT_RECORD_HEADER_SIZE]; T d; };
struct E{};
static OptixDeviceContext ctx; static OptixPipeline pipe; static OptixShaderBindingTable sbt={}; static std::map<int,Mesh> meshes; static Tex texs[2];
static Buf bInst,bInstDev,bMesh,bMat,bIas,bTmp,bPar,bAcc,bAlb,bNrm,bOut,bState,bScr,bA2,bN2,bC2,bInten; static OptixTraversableHandle ias; static SceneIn scene; static int W,H; static OptixDenoiser den; static CUstream stream; static int g_first=0;
static size_t denState,denScratch;

extern "C" {
const char* cf_error(){return g_err.c_str();}
#define TRY try{
#define END return 0;}catch(std::exception&e){g_err=e.what();return 1;}
int cf_init(const char*ir){ TRY
  CU(cudaSetDevice(0)); void*z; CU(cudaMalloc(&z,16)); OX(optixInit()); OptixDeviceContextOptions o={}; OX(optixDeviceContextCreate(0,&o,&ctx)); CU(cudaStreamCreate((cudaStream_t*)&stream));
  std::ifstream f(ir,std::ios::binary); std::stringstream ss; ss<<f.rdbuf(); std::string code=ss.str(); if(code.empty())throw std::runtime_error("device program missing: run make");
  OptixModuleCompileOptions mo={}; mo.optLevel=OPTIX_COMPILE_OPTIMIZATION_LEVEL_3; mo.debugLevel=OPTIX_COMPILE_DEBUG_LEVEL_NONE;
  OptixPipelineCompileOptions po={}; po.traversableGraphFlags=OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING; po.numPayloadValues=5; po.numAttributeValues=2; po.pipelineLaunchParamsVariableName="P"; po.usesPrimitiveTypeFlags=OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
  OptixModule mod; OX(optixModuleCreate(ctx,&mo,&po,code.data(),code.size(),g_log,&g_ln,&mod));
  OptixProgramGroupOptions go={}; OptixProgramGroupDesc d[3]={}; d[0].kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN;d[0].raygen={mod,"__raygen__rg"}; d[1].kind=OPTIX_PROGRAM_GROUP_KIND_MISS;d[1].miss={mod,"__miss__ms"}; d[2].kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;d[2].hitgroup.moduleCH=mod;d[2].hitgroup.entryFunctionNameCH="__closesthit__ch";
  OptixProgramGroup g[3]; OX(optixProgramGroupCreate(ctx,d,3,&go,g_log,&g_ln,g)); OptixPipelineLinkOptions lo={}; lo.maxTraceDepth=1; OX(optixPipelineCreate(ctx,&po,&lo,g,3,g_log,&g_ln,&pipe));
  OptixStackSizes st={}; for(auto x:g)OX(optixUtilAccumulateStackSizes(x,&st,pipe)); uint32_t a,b,c; OX(optixUtilComputeStackSizes(&st,1,0,0,&a,&b,&c)); OX(optixPipelineSetStackSize(pipe,a,b,c,2));
  static Buf rr,rm,rh; Rec<int> r; r.d=0; OX(optixSbtRecordPackHeader(g[0],&r));rr.put(&r,sizeof r); OX(optixSbtRecordPackHeader(g[1],&r));rm.put(&r,sizeof r); OX(optixSbtRecordPackHeader(g[2],&r));rh.put(&r,sizeof r);
  sbt.raygenRecord=rr.d(); sbt.missRecordBase=rm.d();sbt.missRecordStrideInBytes=sizeof r;sbt.missRecordCount=1; sbt.hitgroupRecordBase=rh.d();sbt.hitgroupRecordStrideInBytes=sizeof r;sbt.hitgroupRecordCount=1;
  END }
int cf_resize(int w,int h){ TRY W=w;H=h; size_t n=(size_t)w*h*16; for(Buf*b:{&bAcc,&bAlb,&bNrm,&bOut,&bA2,&bN2,&bC2})b->need(n); bInten.need(4);
  if(den)optixDenoiserDestroy(den); OptixDenoiserOptions o={}; o.guideAlbedo=1;o.guideNormal=1; OX(optixDenoiserCreate(ctx,OPTIX_DENOISER_MODEL_KIND_AOV,&o,&den)); OptixDenoiserSizes s; OX(optixDenoiserComputeMemoryResources(den,w,h,&s)); denState=s.stateSizeInBytes;denScratch=s.withoutOverlapScratchSizeInBytes; if(s.computeIntensitySizeInBytes>denScratch)denScratch=s.computeIntensitySizeInBytes; if(s.computeAverageColorSizeInBytes>denScratch)denScratch=s.computeAverageColorSizeInBytes; bState.need(denState);bScr.need(denScratch); OX(optixDenoiserSetup(den,stream,w,h,bState.d(),denState,bScr.d(),denScratch)); END }
int cf_mesh(int id,int nv,const float*pos,const float*nrm,const float*rest,int nt,const uint32_t*idx,int fast){ TRY Mesh&m=meshes[id]; m.nv=nv;
  if(nv==0||(idx&&nt==0)){m.ok=false;return 0;}
  m.pos.put(pos,(size_t)nv*12); m.nrm.put(nrm,(size_t)nv*12); if(rest)m.rest.put(rest,(size_t)nv*16); if(idx){m.nt=nt;m.idx.put(idx,(size_t)nt*12);}
  OptixBuildInput bi={}; bi.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES; auto&t=bi.triangleArray; CUdeviceptr vp=m.pos.d(); uint32_t fl=OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT; t.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;t.vertexStrideInBytes=12;t.numVertices=nv;t.vertexBuffers=&vp;t.indexFormat=OPTIX_INDICES_FORMAT_UNSIGNED_INT3;t.indexStrideInBytes=12;t.numIndexTriplets=m.nt;t.indexBuffer=m.idx.d();t.flags=&fl;t.numSbtRecords=1;
  OptixAccelBuildOptions ao={}; ao.buildFlags=fast?OPTIX_BUILD_FLAG_PREFER_FAST_BUILD:OPTIX_BUILD_FLAG_PREFER_FAST_TRACE; ao.operation=OPTIX_BUILD_OPERATION_BUILD; OptixAccelBufferSizes s; OX(optixAccelComputeMemoryUsage(ctx,&ao,&bi,1,&s)); bTmp.need(s.tempSizeInBytes); m.gas.need(s.outputSizeInBytes); OX(optixAccelBuild(ctx,stream,&ao,&bi,1,bTmp.d(),bTmp.n,m.gas.d(),m.gas.n,&m.h,0,0)); CU(cudaStreamSynchronize((cudaStream_t)stream)); m.ok=true; END }
int cf_mesh_free(int id){auto i=meshes.find(id); if(i!=meshes.end()){for(Buf*b:{&i->second.pos,&i->second.nrm,&i->second.rest,&i->second.idx,&i->second.gas})if(b->p)cudaFree(b->p);meshes.erase(i);}return 0;}
int cf_instances(int n,const InstanceIn*in){ TRY
  int mx=0; for(auto&k:meshes)if(k.first>mx)mx=k.first; std::vector<MeshDev> md(mx+1); for(auto&k:meshes)md[k.first]={k.second.pos.d(),k.second.nrm.d(),k.second.rest.d(),k.second.idx.d()}; bMesh.put(md.data(),md.size()*sizeof(MeshDev));
  std::vector<OptixInstance> oi; std::vector<InstDev> id; oi.reserve(n); for(int i=0;i<n;i++){auto it=meshes.find(in[i].mesh); if(it==meshes.end()||!it->second.ok)continue; OptixInstance o={}; memcpy(o.transform,in[i].m,48); o.instanceId=(uint32_t)oi.size(); o.visibilityMask=in[i].mask; o.traversableHandle=it->second.h; oi.push_back(o); InstDev d={in[i].mesh,in[i].mat}; memcpy(d.user,in[i].user,16); id.push_back(d);}
  if(oi.empty())throw std::runtime_error("the scene has no meshes"); bInst.put(oi.data(),oi.size()*sizeof(OptixInstance)); bInstDev.put(id.data(),id.size()*sizeof(InstDev)); OptixBuildInput bi={}; bi.type=OPTIX_BUILD_INPUT_TYPE_INSTANCES; bi.instanceArray.instances=bInst.d();bi.instanceArray.numInstances=(uint32_t)oi.size();
  OptixAccelBuildOptions ao={}; ao.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;ao.operation=OPTIX_BUILD_OPERATION_BUILD; OptixAccelBufferSizes s; OX(optixAccelComputeMemoryUsage(ctx,&ao,&bi,1,&s)); bTmp.need(s.tempSizeInBytes);bIas.need(s.outputSizeInBytes); OX(optixAccelBuild(ctx,stream,&ao,&bi,1,bTmp.d(),bTmp.n,bIas.d(),bIas.n,&ias,0,0)); CU(cudaStreamSynchronize((cudaStream_t)stream)); END }
int cf_materials(int n,const Material*m){TRY bMat.put(m,n*sizeof(Material)); END }
int cf_texture(int slot,int w,int h,const float*rgba){TRY Tex&t=texs[slot]; auto cd=cudaCreateChannelDesc<float4>(); if(t.w!=w||t.h!=h){ if(t.t)cudaDestroyTextureObject(t.t); if(t.a)cudaFreeArray(t.a); CU(cudaMallocArray(&t.a,&cd,w,h)); cudaResourceDesc rd={}; rd.resType=cudaResourceTypeArray;rd.res.array.array=t.a; cudaTextureDesc td={}; td.addressMode[0]=td.addressMode[1]=cudaAddressModeWrap;td.filterMode=cudaFilterModeLinear;td.readMode=cudaReadModeElementType;td.normalizedCoords=1; CU(cudaCreateTextureObject(&t.t,&rd,&td,0)); t.w=w;t.h=h; } CU(cudaMemcpy2DToArray(t.a,0,0,rgba,(size_t)w*16,(size_t)w*16,h,cudaMemcpyHostToDevice)); END }
int cf_scene(const SceneIn*s){scene=*s;return 0;}
int cf_clear(){TRY size_t n=(size_t)W*H*16; CU(cudaMemset(bAcc.p,0,n));CU(cudaMemset(bAlb.p,0,n));CU(cudaMemset(bNrm.p,0,n)); g_first=0; END}
int cf_render(int spp,uint64_t seed){TRY Params p={}; p.accum=bAcc.d();p.albedo=bAlb.d();p.normal=bNrm.d();p.w=W;p.h=H;p.spp=spp;p.first=g_first;p.seed=seed;p.handle=ias;p.mesh=bMesh.d();p.inst=bInstDev.d();p.mats=bMat.d();p.tex_caustic=texs[0].t;p.tex_sea=texs[1].t;p.s=scene; g_first+=spp; bPar.put(&p,sizeof p); OX(optixLaunch(pipe,stream,bPar.d(),sizeof(Params),&sbt,W,H,1)); CU(cudaStreamSynchronize((cudaStream_t)stream)); END }
int cf_resolve(float*out,int denoise,float blend){TRY size_t n=(size_t)W*H; std::vector<float4> c(n),a(n),m(n); CU(cudaMemcpy(c.data(),bAcc.p,n*16,cudaMemcpyDeviceToHost)); 
  #pragma omp parallel for
  for(size_t i=0;i<n;i++){float k=1.f/(c[i].w>0?c[i].w:1);c[i].x*=k;c[i].y*=k;c[i].z*=k;}
  if(!denoise){memcpy(out,c.data(),n*16);return 0;}
  CU(cudaMemcpy(a.data(),bAlb.p,n*16,cudaMemcpyDeviceToHost));CU(cudaMemcpy(m.data(),bNrm.p,n*16,cudaMemcpyDeviceToHost));
  #pragma omp parallel for
  for(size_t i=0;i<n;i++){float k=1.f/(c[i].w>0?c[i].w:1);a[i].x*=k;a[i].y*=k;a[i].z*=k;m[i].x*=k;m[i].y*=k;m[i].z*=k;}
  bC2.put(c.data(),n*16);bA2.put(a.data(),n*16);bN2.put(m.data(),n*16);
  auto im=[&](Buf&b){OptixImage2D i={};i.data=b.d();i.width=W;i.height=H;i.pixelStrideInBytes=16;i.rowStrideInBytes=W*16;i.format=OPTIX_PIXEL_FORMAT_FLOAT4;return i;};
  OptixDenoiserParams dp={}; static Buf avg; avg.need(12); OptixImage2D ci=im(bC2); OX(optixDenoiserComputeAverageColor(den,stream,&ci,avg.d(),bScr.d(),denScratch)); dp.hdrAverageColor=avg.d(); dp.blendFactor=blend; OptixDenoiserGuideLayer g={}; g.albedo=im(bA2);g.normal=im(bN2); OptixDenoiserLayer l={}; l.input=ci;l.output=im(bOut); OX(optixDenoiserInvoke(den,stream,&dp,bState.d(),denState,&g,&l,1,0,0,bScr.d(),denScratch)); CU(cudaStreamSynchronize((cudaStream_t)stream)); CU(cudaMemcpy(out,bOut.p,n*16,cudaMemcpyDeviceToHost)); END }
}
