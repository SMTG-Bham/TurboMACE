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

// Fail only the producer's next allocation, so waiter scheduling cannot consume
// the fault intended for bounded compiler-diagnostic construction.
thread_local bool fail_next_allocation = false;
void* operator new(std::size_t bytes) {
  if(fail_next_allocation){fail_next_allocation=false;throw std::bad_alloc();}
  if(void* pointer=std::malloc(bytes?bytes:1))return pointer;
  throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept {std::free(pointer);}
void operator delete(void* pointer,std::size_t) noexcept {std::free(pointer);}
struct DiagnosticFailure : std::exception {
  const char* what() const noexcept override {return "compiler failure before bounded diagnostic allocation";}
};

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
  if(failure=="compile_oom")throw std::bad_alloc();
  {std::unique_lock lock(compiler_mutex);++entered_compile;compiler_changed.notify_all();
   compiler_changed.wait(lock,[]{return !block_compile;});}
  if(failure=="diagnostic_oom"){fail_next_allocation=true;throw DiagnosticFailure{};}
  assert(n==5 && (std::string(flags[0])=="--gpu-architecture=gfx90a" ||
                   std::string(flags[0])=="--gpu-architecture=gfx1100") && std::string(flags[3])=="-fno-fast-math");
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
static std::function<void(unsigned,unsigned,hipStream_t,void**)> inspect_launch;
hipError_t hipModuleLaunchKernel(hipFunction_t f,unsigned grid,unsigned,unsigned,unsigned block,unsigned,unsigned,unsigned,
                                hipStream_t stream,void** args,void**) {
  if (inspect_launch) inspect_launch(grid,block,stream,args);
  assert(f->module->device==hip_test::current_device);++launches;
  queued[stream].push_back([=] { assert(modules.count(f->module)); });
  return failure=="launch" || failure=="launch_sync" ? hipErrorInvalidValue : hipSuccess;
}
#include "hip_rtc_prepare.hpp"
#include "hip_rtc_prewarm.hpp"
#include "hip_rtc_add.hpp"
#include "hip_rtc_program.hpp"
#include "hip_symcon_dispatch.hpp"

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
    {
      // Each part is resolved before any submission. A failure preparing
      // part two discards the first one, without touching the inputs.
      struct Owner {
        int device = 0;
        std::vector<std::string> notices;
        void notify(const std::string& text) { notices.push_back(text); }
      } engine;
      Family family;
      family.tried = true;
      family.context = std::make_shared<ProgramContext>(library,fingerprints,cache::Store({}),"gfx90a",60342134);
      std::vector<std::unique_ptr<PreparedKernel>> parts;
      auto build = [&](ProgramContext& context) {
        decltype(parts) staged;
        for (const char* entry : {"first", "second"}) {
          if (staged.size() == 1) failure = "function";
          staged.push_back(std::make_unique<PreparedKernel>(context,0,request,entry));
        }
        parts = std::move(staged);
      };
      const int before = launches;
      family.prepare(engine,"test",build);
      assert(parts.empty() && modules.empty() && launches == before);
      assert(family.fallbacks == 1 && engine.notices.size() == 1);
      family.prepare(engine,"test",build);
      assert(family.fallbacks == 2 && engine.notices.size() == 1);
      failure="load_oom";
      try { family.prepare(engine,"test",build); assert(false); } catch (const OutOfMemory&) {}
      assert(family.fallbacks == 2 && modules.empty());
      failure.clear();
      Stream stream(0);
      PreparedKernel ready(*family.context,0,request,"first");
      failure="function";  // A pre-resolved entry never needs a second lookup.
      ready.launch(*family.context,1,64,nullptr,stream.handle);
      failure="launch";
      try { ready.launch(*family.context,1,64,nullptr,stream.handle); assert(false); }
      catch (const RuntimeError&) {}
      failure.clear();
      std::map<std::string,int64_t> counters;
      family.report(counters,"test");
      assert(counters.at("test_launches") == 1 && counters.at("test_fallbacks") == 2);
      assert(counters.at("test_memory_hits") >= 4 && counters.at("test_retained_code_bytes") > 0);
    }
    assert(modules.empty() && hip_test::current_device == 1);
    symcon_test::run(library,fingerprints);
    assert(modules.empty() && hip_test::current_device == 1);
    cache::Store disabled({});
    assert(!disabled.load(key,unchanged) && !disabled.store(key,code.bytes));
    assert(cache::file_digest(store.path(key)).size()==64);
    {
      // Integration boundary: never select a partial-write fallback when its
      // output aliases an input, and drain failed submissions before recovery.
      auto context=std::make_shared<AddContext>(library,fingerprints,cache::Store({}),"gfx90a",60342134);
      PreparedAdd add(context,0,3,false);
      Stream stream(0);
      const void* a=reinterpret_cast<void*>(uintptr_t(0x1000));
      const void* b=reinterpret_cast<void*>(uintptr_t(0x2000));
      void* output=reinterpret_cast<void*>(uintptr_t(0x3000));
      std::string diagnostic;
      const int before_launches=launches;
      hip_test::last_error=hipErrorInvalidValue;failure="function";
      bool prior_propagated=false;
      try{(void)add.launch(2,a,b,output,stream.handle,diagnostic);}
      catch(const RuntimeError& error){prior_propagated=std::string(error.what()).find("prior HIP error")!=std::string::npos;}
      assert(prior_propagated && launches==before_launches && diagnostic.empty());
      assert(hip_test::current_device==1); // Failure predates any optional device change.
      failure.clear();
      assert(!add.launch(2,a,b,const_cast<void*>(a),stream.handle,diagnostic));
      assert(launches==before_launches);
      assert(add.launch(2,a,b,output,stream.handle,diagnostic));
      assert(context->preparations==1 && context->launches==1);
      failure="launch";
      assert(!add.launch(2,a,b,output,stream.handle,diagnostic));
      assert(!diagnostic.empty() && queued[stream.handle].empty() && context->fallbacks==1);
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
      // Complete identity, independent of disk storage: one code object may
      // serve many modules, but source/precision/runtime/target never collide.
      auto context=std::make_shared<AddContext>(library,fingerprints,cache::Store({}),"gfx90a",60342134);
      auto request=add_request(96,false,"gfx90a",60342134);
      const int before=compiler_calls;
      auto first=context->prepare(request),second=context->prepare(request);
      assert(first==second && compiler_calls==before+1 && context->memory_hits==1);
      assert(context->retained_code_bytes()==object.size());
      auto changed=request;changed.source+="\n// changed source";
      assert(context->prepare(changed)!=first && compiler_calls==before+2);
      changed=request;changed.precision="fp32";
      assert(context->prepare(changed)!=first && compiler_calls==before+3);
      changed=request;changed.runtime_abi++;
      assert(context->prepare(changed)!=first && compiler_calls==before+4);
      changed=request;changed.target="gfx1100";
      assert(context->prepare(changed)!=first && compiler_calls==before+5);
      changed=request;changed.headers.push_back({"helper.h","inline value"});
      assert(context->prepare(changed)!=first && compiler_calls==before+6);
      setenv("HIPRTC_COMPILE_OPTIONS_APPEND","-ffast-math",1);
      try{(void)context->prepare(request);assert(false);}catch(const std::invalid_argument&){}
      unsetenv("HIPRTC_COMPILE_OPTIONS_APPEND");assert(compiler_calls==before+6);
      auto fingerprints_changed=fingerprints;fingerprints_changed.compiler[0]='a';
      auto other=std::make_shared<AddContext>(library,fingerprints_changed,cache::Store({}),"gfx90a",60342134);
      assert(other->prepare(request)!=first && compiler_calls==before+7);
      // Dropping context ownership does not invalidate an already prepared object.
      std::weak_ptr<const cache::Prepared> retained=first;
      context.reset();assert(!retained.expired() && first->object.bytes==object);
      second.reset();first.reset();assert(retained.expired());
    }
    {
      auto context=std::make_shared<AddContext>(library,fingerprints,cache::Store({}),"gfx90a",60342134);
      const auto request=add_request(128,false,"gfx90a",60342134);
      std::vector<AddContext::Object> results(8);
      std::vector<std::exception_ptr> errors(8);
      {std::lock_guard lock(compiler_mutex);block_compile=true;}
      const int before=compiler_calls,entered=entered_compile;
      std::vector<std::thread> waiters;
      for(size_t i=0;i<results.size();++i)waiters.emplace_back([&,i,context]{
        try{results[i]=context->prepare(request);}catch(...){errors[i]=std::current_exception();}
      });
      {std::unique_lock lock(compiler_mutex);assert(compiler_changed.wait_for(lock,std::chrono::seconds(3),[&]{return entered_compile>entered;}));block_compile=false;}
      compiler_changed.notify_all();for(auto& thread:waiters)thread.join();
      assert(compiler_calls==before+1 && context->memory_hits==7);
      for(size_t i=0;i<results.size();++i)assert(!errors[i] && results[i]==results[0]);
      // Same rule for concurrent stale-disk rejection: refresh the exact old
      // pointer once, not an in-flight replacement another waiter already made.
      auto disk=std::make_shared<AddContext>(library,fingerprints,store,"gfx90a",60342134);
      auto saved=disk->prepare(request);assert(!saved->from_cache && saved->stored);
      auto refresh=std::make_shared<AddContext>(library,fingerprints,store,"gfx90a",60342134);
      auto stale=refresh->prepare(request);assert(stale->from_cache);
      const int before_refresh=compiler_calls;
      waiters.clear();
      for(size_t i=0;i<results.size();++i)waiters.emplace_back([&,i,refresh]{results[i]=refresh->prepare(request,stale);});
      for(auto& thread:waiters)thread.join();
      assert(compiler_calls==before_refresh+1);
      for(const auto& result:results)assert(result==results[0] && !result->from_cache);
      auto pressure=std::make_shared<AddContext>(library,fingerprints,store,"gfx90a",60342134);
      const int before_pressure=compiler_calls;
      failure="load_oom";
      try{PreparedAdd module(pressure,0,128,false);assert(false);}catch(const OutOfMemory&){}
      assert(compiler_calls==before_pressure && modules.empty());
      failure.clear();{PreparedAdd retry(pressure,0,128,false);}
      assert(compiler_calls==before_pressure); // Driver OOM never recompiles valid code.
    }
    {
      auto context=std::make_shared<AddContext>(library,fingerprints,cache::Store({}),"gfx90a",60342134,1);
      const auto request=add_request(1,false,"gfx90a",60342134);
      const int before=compiler_calls;
      auto first=context->prepare(request),second=context->prepare(request);
      assert(first!=second && compiler_calls==before+2 && context->retained_code_bytes()==0);
      // Broken source is memoized; transient allocation pressure is retriable.
      auto failures=std::make_shared<AddContext>(library,fingerprints,cache::Store({}),"gfx90a",60342134);
      failure="compile";const int before_failure=compiler_calls;
      std::string reason;
      for(int i=0;i<2;++i)try{(void)failures->prepare(request);assert(false);}
        catch(const std::runtime_error& error){if(i)assert(reason==error.what());reason=error.what();}
      assert(compiler_calls==before_failure+1);failure.clear();
      auto pressure=std::make_shared<AddContext>(library,fingerprints,cache::Store({}),"gfx90a",60342134);
      failure="compile_oom";
      try{(void)pressure->prepare(request);assert(false);}catch(const std::bad_alloc&){}
      failure.clear();assert(pressure->prepare(request));
      // All current waiters receive typed pressure when constructing a failure
      // diagnostic itself allocates unsuccessfully. The next call must retry,
      // rather than observe a permanently memoized broken promise.
      auto diagnostic_pressure=std::make_shared<AddContext>(library,fingerprints,cache::Store({}),"gfx90a",60342134);
      std::vector<std::exception_ptr> errors(8);
      std::vector<std::thread> waiters;
      failure="diagnostic_oom";
      {std::lock_guard lock(compiler_mutex);block_compile=true;}
      const int before_diagnostic=compiler_calls,entered=entered_compile;
      waiters.emplace_back([&]{try{(void)diagnostic_pressure->prepare(request);}catch(...){errors[0]=std::current_exception();}});
      {std::unique_lock lock(compiler_mutex);assert(compiler_changed.wait_for(lock,std::chrono::seconds(3),[&]{return entered_compile>entered;}));}
      for(size_t i=1;i<errors.size();++i)waiters.emplace_back([&,i]{
        try{(void)diagnostic_pressure->prepare(request);}catch(...){errors[i]=std::current_exception();}
      });
      const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(3);
      while(diagnostic_pressure->memory_hits!=7 && std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
      assert(diagnostic_pressure->memory_hits==7);
      {std::lock_guard lock(compiler_mutex);block_compile=false;}compiler_changed.notify_all();
      for(auto& waiter:waiters)waiter.join();
      for(const auto& error:errors){assert(error);try{std::rethrow_exception(error);assert(false);}catch(const std::bad_alloc&){}}
      assert(compiler_calls==before_diagnostic+1);failure.clear();
      assert(diagnostic_pressure->prepare(request) && compiler_calls==before_diagnostic+2);
      // A prepared module keeps its context alive until code is drained/unloaded.
      std::weak_ptr<AddContext> owner=pressure;
      auto module=std::make_unique<PreparedAdd>(pressure,0,1,false);
      const int before_other_module=compiler_calls;
      try{PreparedAdd foreign(pressure,1,1,false);assert(false);}catch(const std::invalid_argument&){}
      auto other_module=std::make_unique<PreparedAdd>(pressure,0,1,false);
      assert(compiler_calls==before_other_module && modules.size()==2);
      pressure.reset();assert(!owner.expired());module.reset();assert(!owner.expired());
      other_module.reset();assert(owner.expired());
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
      std::optional<PreparationQueue::Ticket> abandoned;
      const int before_abandon=compiler_calls;
      {
        PreparationOwner destroyed_owner;
        abandoned=queue.submit(destroyed_owner,different);assert(abandoned);
      } // Destructor suppresses publication; no prompt-wakeup claim.
      queue.drop(first);assert(!queue.take(*ticket).prepared);
      {std::lock_guard lock(compiler_mutex);block_compile=false;}compiler_changed.notify_all();
      queue.drain(first);assert(queue.retained_bytes()==0);
      assert(!queue.take(*abandoned).prepared && compiler_calls==before_abandon);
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
