// Host stand-ins exercise resource publication/cleanup only, not HIP compilation or GPU execution.
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <functional>
#include <map>
#include <set>
#include <vector>
#include <cstring>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <sys/wait.h>

struct MockRtcProgram {};
namespace {
std::string failure;
std::set<hiprtcProgram> programs;
std::atomic<int> destroyed{0},compiler_calls{0};
int launches = 0, unloads = 0;
std::mutex compiler_mutex;
std::condition_variable compiler_changed;
bool block_compile=false;
std::atomic<int> entered_compile{0};
std::vector<char> object;
std::map<hipStream_t, std::vector<std::function<void()>>> queued;
std::vector<hipStream_t> synchronized;
void field(std::vector<char>& b, size_t at, uint64_t value, size_t bytes) {
  for (size_t i = 0; i < bytes; ++i) { b[at + i] = char(value & 255); value >>= 8; }
}
std::vector<char> elf() {
  std::vector<char> b(184, 0);
  b[0]=0x7f;b[1]='E';b[2]='L';b[3]='F';b[4]=2;b[5]=1;b[6]=1;b[7]=64;
  field(b,16,3,2);field(b,18,224,2);field(b,20,1,4);field(b,32,64,8);field(b,40,120,8);
  field(b,52,64,2);field(b,54,56,2);field(b,56,1,2);field(b,58,64,2);field(b,60,1,2);
  return b;
}
hiprtcResult status(const char* name) { return failure == name ? HIPRTC_ERROR_INVALID_INPUT : HIPRTC_SUCCESS; }
}
extern "C" {
hiprtcResult hiprtcVersion(int* major,int* minor) { *major=6;*minor=3;return status("version"); }
hiprtcResult hiprtcCreateProgram(hiprtcProgram* p,const char*,const char*,int n,const char*const* sources,const char*const* names) {
  std::lock_guard lock(compiler_mutex);
  if(n) { assert(n==1 && std::string(names[0])=="helper.h" && std::string(sources[0])=="inline value"); }
  *p=new MockRtcProgram;programs.insert(*p);return status("create");
}
hiprtcResult hiprtcDestroyProgram(hiprtcProgram* p) { std::lock_guard lock(compiler_mutex);assert(programs.erase(*p)==1);delete *p;*p=nullptr;++destroyed;return HIPRTC_SUCCESS; }
hiprtcResult hiprtcCompileProgram(hiprtcProgram,int n,const char*const* flags) {
  ++compiler_calls;
  {std::unique_lock lock(compiler_mutex);++entered_compile;compiler_changed.notify_all();
   compiler_changed.wait(lock,[]{return !block_compile;});}
  assert(n==5 && std::string(flags[0])=="--gpu-architecture=gfx90a" && std::string(flags[3])=="-fno-fast-math");
  return failure=="compile" || failure=="log_size" || failure=="log" ? HIPRTC_ERROR_COMPILATION : HIPRTC_SUCCESS;
}
hiprtcResult hiprtcGetProgramLogSize(hiprtcProgram,size_t* n) { *n=7;return status("log_size"); }
hiprtcResult hiprtcGetProgramLog(hiprtcProgram,char* p) { std::memcpy(p,"badsrc",7);return status("log"); }
hiprtcResult hiprtcGetCodeSize(hiprtcProgram,size_t* n) { *n=object.size();return status("code_size"); }
hiprtcResult hiprtcGetCode(hiprtcProgram,char* p) { std::memcpy(p,object.data(),object.size());return status("code"); }
const char* hiprtcGetErrorString(hiprtcResult) { return "mock RTC error"; }
}
struct TestHipFunction { TestHipModule* module; };
struct TestHipModule { int device; TestHipFunction function; };
namespace { std::set<hipModule_t> modules; }
hipError_t hipStreamSynchronize(hipStream_t stream) {
  assert(stream && stream->device==hip_test::current_device);
  if(failure=="launch_sync")return hipErrorInvalidValue;
  synchronized.push_back(stream);
  auto work=std::move(queued[stream]);queued[stream].clear();for(auto& f:work)f();return hipSuccess;
}
hipError_t hipModuleLoadData(hipModule_t* out,const void*) {
  *out=new TestHipModule{hip_test::current_device,{nullptr}};(*out)->function.module=*out;modules.insert(*out);
  return failure=="load" ? hipErrorInvalidValue : failure=="load_oom" ? hipErrorOutOfMemory : hipSuccess;
}
hipError_t hipModuleUnload(hipModule_t p) {
  assert(p->device==hip_test::current_device && modules.count(p));
  for(auto& [stream,work]:queued)assert(work.empty());
  if(failure=="unload")return hipErrorInvalidValue;
  modules.erase(p);delete p;++unloads;return hipSuccess;
}
hipError_t hipModuleGetFunction(hipFunction_t* f,hipModule_t m,const char*) {
  assert(m->device==hip_test::current_device);*f=&m->function;return failure=="function" ? hipErrorInvalidValue : hipSuccess;
}
hipError_t hipModuleLaunchKernel(hipFunction_t f,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,
                                hipStream_t stream,void**,void**) {
  assert(f->module->device==hip_test::current_device);++launches;
  queued[stream].push_back([=] { assert(modules.count(f->module)); });
  return failure=="launch" || failure=="launch_sync" ? hipErrorInvalidValue : hipSuccess;
}
#include "hip_rtc_prepare.hpp"
#include "hip_rtc_prewarm.hpp"
#include "hip_rtc_add.hpp"

int main() {
  using namespace turbomace::hip_detail;
  using namespace turbomace::hip_detail::rtc;
  object=elf();
  CompilerApi api{hiprtcVersion,hiprtcCreateProgram,hiprtcDestroyProgram,hiprtcCompileProgram,
                  hiprtcGetProgramLogSize,hiprtcGetProgramLog,hiprtcGetCodeSize,hiprtcGetCode,hiprtcGetErrorString};
  auto library=std::make_shared<CompilerLibrary>(api,"mock/compiler");
  Request request{"kernel", "test.hip", "gfx90a", "fp64", {{"helper.h","inline value"}}, 60342134};
  for(const std::string stage:{"version","create","compile","log_size","log","code_size","code"}) {
    failure=stage;
    try { (void)compile(library,request);assert(false); } catch(const std::runtime_error& e) {
      if(stage=="compile")assert(std::string(e.what()).find("badsrc")!=std::string::npos);
    }
    assert(programs.empty());
  }
  failure.clear();auto code=compile(library,request);assert(programs.empty() && destroyed==7);
  assert(code.identity.compiler_major==6 && code.identity.compiler_minor==3 && code.identity.options.size()==5);
  for(const char* variable:{"HIPRTC_COMPILE_OPTIONS_APPEND","AMD_COMGR_DRIVER_OPTIONS_APPEND"}) {
    setenv(variable,"-ffast-math",1);
    try{(void)options(request);assert(false);}catch(const std::invalid_argument&){}
    unsetenv(variable);
  }
  for(auto bad:{std::string("sm_80"),std::string("gfx90a -ffast-math")}) {
    auto r=request;r.target=bad;try{compile(library,r);assert(false);}catch(const std::invalid_argument&){}
  }
  for(int i=0;i<6;++i) {
    auto bad=code.bytes;
    if(i==0)bad.resize(63);
    if(i==1)bad[18]=char(190); // CUDA machine type, never accepted as AMD.
    if(i==2)field(bad,32,UINT64_MAX,8);
    if(i==3)field(bad,64+8,183,8),field(bad,64+32,2,8);
    if(i==4)field(bad,120+24,183,8),field(bad,120+32,2,8);
    if(i==5)field(bad,120+4,0x10008,4),field(bad,120+24,183,8),field(bad,120+32,2,8);
    try{validate_object(bad);assert(false);}catch(const std::invalid_argument&){}
  }
  hip_test::runtime_version=60342134;hip_test::current_device=1;
  {
    Stream a(0),b(0),foreign(1);
    Module module(0);
    auto launch=[&](hipStream_t s){module.launch("entry",1,1,1,64,1,1,0,nullptr,s);};
    auto wrong=code;wrong.identity.target="gfx1100";
    try{module.load(wrong);assert(false);}catch(const std::invalid_argument&){}
    assert(!module.loaded() && modules.empty());
    failure="load";try{module.load(code);assert(false);}catch(const RuntimeError&){}
    assert(!module.loaded() && modules.empty());failure.clear();
    module.load(code);assert(module.loaded() && hip_test::current_device==1);
    hip_test::inject("hipEventCreateWithFlags",hipErrorOutOfMemory);
    try{launch(a.handle);assert(false);}catch(const OutOfMemory&){}
    assert(launches==0 && queued[a.handle].empty());
    try{launch(foreign.handle);assert(false);}catch(const std::invalid_argument&){}
    launch(a.handle);assert(!queued[a.handle].empty());
    hip_test::inject("hipEventRecord",hipErrorInvalidValue);
    try{launch(b.handle);assert(false);}catch(const RuntimeError&){}
    assert(queued[a.handle].empty() && queued[b.handle].empty() && synchronized.back()==b.handle);
    failure="launch";try{launch(a.handle);assert(false);}catch(const RuntimeError&){}
    assert(queued[a.handle].empty() && synchronized.back()==a.handle);failure.clear();
    launch(b.handle);
    failure="unload";try{module.reset();assert(false);}catch(const RuntimeError&){}
    assert(!module.loaded() && queued[b.handle].empty());failure.clear();module.reset();assert(modules.empty());
    module.load(code);launch(a.handle); // Destructor drains before unloading code.
  }
  assert(modules.empty() && hip_test::events.empty() && hip_test::streams.empty() && hip_test::current_device==1);
  std::atomic<int> notices{0},generic{0};
  Fallback fallback([&](const std::string& reason){assert(reason=="failed compile");++notices;});
  auto run=[&]{assert(!fallback.prepare_or_generic([]{throw std::runtime_error("failed compile");},[&]{++generic;}));};
  std::vector<std::thread> threads;for(int i=0;i<8;++i)threads.emplace_back(run);for(auto& t:threads)t.join();
  assert(notices==1 && generic==8);
  assert(fallback.prepare_or_generic([]{},[]{assert(false);}));
  {
    cache::Sha256 hash;hash.update("abc",3);cache::Key digest;hash.finish(digest.bytes);
    assert(digest.hex()=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const auto temp=std::filesystem::canonical(std::filesystem::temp_directory_path());
    const auto directory=temp/("turbomace-hiprtc-"+std::to_string(getpid()));
    cache::Store store(directory);
    cache::Fingerprints fingerprints{std::string(64,'1'),std::string(64,'2'),std::string(64,'3')};
    auto key=cache::key(request,6,3,fingerprints);
    auto altered=request;altered.target="gfx1100";
    assert(cache::key(altered,6,3,fingerprints).hex()!=key.hex());
    altered=request;altered.precision="fp32";
    assert(cache::key(altered,6,3,fingerprints).hex()!=key.hex());
    altered=request;altered.runtime_abi++;
    assert(cache::key(altered,6,3,fingerprints).hex()!=key.hex());
    altered=request;altered.headers[0].source+=" ";
    assert(cache::key(altered,6,3,fingerprints).hex()!=key.hex());
    auto other=fingerprints;other.dependencies[0]='4';
    assert(cache::key(request,6,3,other).hex()!=key.hex());
    const int before=compiler_calls;
    auto cold=cache::compile_cached(library,request,fingerprints,store);
    auto warm=cache::compile_cached(library,request,fingerprints,store);
    assert(!cold.from_cache && cold.stored && warm.from_cache && compiler_calls==before+1);
    assert(cold.object.bytes==warm.object.bytes);
    // A corrupt payload never publishes partial bytes and is replaced by one compile.
    {std::fstream file(store.path(key),std::ios::in|std::ios::out|std::ios::binary);file.seekp(88);file.put('x');}
    std::vector<char> unchanged{'x'};
    assert(!store.load(key,unchanged) && unchanged==std::vector<char>{'x'});
    auto refreshed=cache::compile_cached(library,request,fingerprints,store);
    assert(!refreshed.from_cache && refreshed.stored && compiler_calls==before+2);
    // Unknown format (including the CUDA cache magic) is always a miss.
    {std::fstream file(store.path(key),std::ios::in|std::ios::out|std::ios::binary);file.write("TMKCUBN",7);}
    assert(!store.load(key,unchanged));assert(store.store(key,code.bytes));
    // Atomic publication remains valid with independent process writers/readers.
    std::vector<pid_t> children;
    for(int i=0;i<2;++i){pid_t child=fork();assert(child>=0);if(!child){for(int n=0;n<8;++n)if(!store.store(key,code.bytes))_exit(1);_exit(0);}children.push_back(child);}
    for(int n=0;n<40;++n){std::vector<char> loaded;assert(store.load(key,loaded) && loaded==code.bytes);}
    for(auto child:children){int status=0;assert(waitpid(child,&status,0)==child && WIFEXITED(status) && WEXITSTATUS(status)==0);}
    // A cached driver's rejection refreshes once, then propagates a second failure.
    {
      Module module(0);failure="load";const int count=compiler_calls;
      try{prepare_cached(library,request,fingerprints,store,module);assert(false);}catch(const RuntimeError&){}
      assert(compiler_calls==count+1 && !module.loaded() && modules.empty());
      failure.clear();auto loaded=prepare_cached(library,request,fingerprints,store,module);
      assert(loaded.cache_hit && !loaded.refreshed && module.loaded());module.reset();
      failure="load_oom";const int before_oom=compiler_calls;
      try{prepare_cached(library,request,fingerprints,store,module);assert(false);}catch(const OutOfMemory&){}
      assert(compiler_calls==before_oom && !module.loaded() && modules.empty());failure.clear();
    }
    cache::Store disabled({});
    assert(!disabled.load(key,unchanged) && !disabled.store(key,code.bytes));
    assert(cache::file_digest(store.path(key)).size()==64);
    {
      // Integration boundary: never select a partial-write fallback when its
      // output aliases an input, and drain failed submissions before recovery.
      AddContext context(library,fingerprints,cache::Store({}),"gfx90a",60342134);
      PreparedAdd add(context,0,3,false);
      Stream stream(0);
      const void* a=reinterpret_cast<void*>(uintptr_t(0x1000));
      const void* b=reinterpret_cast<void*>(uintptr_t(0x2000));
      void* output=reinterpret_cast<void*>(uintptr_t(0x3000));
      std::string diagnostic;
      const int before_launches=launches;
      assert(!add.launch(2,a,b,const_cast<void*>(a),stream.handle,diagnostic));
      assert(launches==before_launches);
      assert(add.launch(2,a,b,output,stream.handle,diagnostic));
      assert(context.preparations==1 && context.launches==1);
      failure="launch";
      assert(!add.launch(2,a,b,output,stream.handle,diagnostic));
      assert(!diagnostic.empty() && queued[stream.handle].empty() && context.fallbacks==1);
      failure.clear();
      const int after_failure=launches;
      assert(!add.launch(2,a,b,output,stream.handle,diagnostic));
      assert(launches==after_failure); // Failed module stays disabled.
      {
        PreparedAdd broken(context,0,3,false);
        failure="launch_sync";
        bool propagated=false;
        try{(void)broken.launch(2,a,b,output,stream.handle,diagnostic);}
        catch(const RuntimeError&){propagated=true;}
        assert(propagated && !queued[stream.handle].empty());
        failure.clear(); // Destructor can now drain; no generic work was selected.
      }
      setenv("TM_HIP_RTC_ADD","1",1);setenv("TM_JIT","0",1);
      assert(!add_enabled());unsetenv("TM_JIT");assert(add_enabled());unsetenv("TM_HIP_RTC_ADD");
    }
    {
      cache::Store no_disk({});
      PreparationQueue queue(library,fingerprints,no_disk,1,2,4096);
      PreparationOwner first,second;
      {std::lock_guard lock(compiler_mutex);block_compile=true;}
      const int entered=entered_compile;
      auto ticket=queue.submit(first,request);assert(ticket);
      {std::unique_lock lock(compiler_mutex);assert(compiler_changed.wait_for(lock,std::chrono::seconds(3),[&]{return entered_compile>entered;}));}
      auto duplicate=queue.submit(first,request);assert(duplicate && duplicate->key==ticket->key);
      auto different=request;different.source+=" second";
      auto pending=queue.submit(second,different);assert(pending);
      different.source+=" third";assert(!queue.submit(second,different)); // Job limit.
      queue.drop(second);assert(!queue.take(*pending).prepared);
      queue.drop(first);assert(!queue.take(*ticket).prepared);
      {std::lock_guard lock(compiler_mutex);block_compile=false;}compiler_changed.notify_all();
      queue.drain(first);assert(queue.retained_bytes()==0);
      PreparationOwner next;
      auto next_ticket=queue.submit(next,request);assert(next_ticket && next_ticket->owner!=ticket->owner);
      auto ready=queue.take(*next_ticket);assert(ready.prepared && ready.prepared->object.bytes==code.bytes);
      assert(queue.retained_bytes()==0);
      failure="compile";
      auto bad=queue.submit(next,request);assert(bad);
      auto failed=queue.take(*bad);assert(!failed.prepared && !failed.error.empty());
      failure.clear();
    }
    {
      PreparationQueue bounded(library,fingerprints,cache::Store({}),1,2,128);
      PreparationOwner owner;auto huge=request;huge.source.resize(129,'x');
      assert(!bounded.submit(owner,huge)); // Reject before copying oversized source.
      auto ticket=bounded.submit(owner,request);assert(ticket);
      auto result=bounded.take(*ticket);assert(!result.prepared && result.error=="preparation code budget exceeded");
      assert(bounded.retained_bytes()==0);
    }
    {
      PreparationQueue parallel(library,fingerprints,cache::Store({}),2,4,4096);
      PreparationOwner owner;
      {std::lock_guard lock(compiler_mutex);block_compile=true;}
      const int entered=entered_compile;
      auto first=parallel.submit(owner,request);auto other_request=request;other_request.source+=" other";
      auto second=parallel.submit(owner,other_request);assert(first && second);
      {std::unique_lock lock(compiler_mutex);assert(compiler_changed.wait_for(lock,std::chrono::seconds(3),[&]{return entered_compile>=entered+2;}));block_compile=false;}
      compiler_changed.notify_all();
      assert(parallel.take(*first).prepared && parallel.take(*second).prepared);
    }
    {
      PreparationQueue disabled_queue(library,fingerprints,cache::Store({}),0,2,4096);
      PreparationOwner owner;assert(!disabled_queue.submit(owner,request));
    }
    assert(programs.empty());
    // This test owns only the uniquely named directory immediately below temp.
    assert(directory.parent_path()==temp && directory.filename().string().starts_with("turbomace-hiprtc-"));
    std::filesystem::remove_all(directory);
  }
}
