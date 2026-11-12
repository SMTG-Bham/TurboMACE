#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <dlfcn.h>
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <link.h>
#include <string.h>
using Malloc = int (*)(void**,size_t);
using Free = int (*)(void*);
using Info = int (*)(size_t*,size_t*);
static Malloc real_malloc;
static Free real_free;
static Info real_info;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static __thread int inside;
static int find_provider(dl_phdr_info* item,size_t,void*) {
  if (!item->dlpi_name || !strstr(item->dlpi_name,"libamdhip64")) return 0;
  void* h=dlopen(item->dlpi_name,RTLD_LAZY|RTLD_NOLOAD);
  if (!h) return 0;
  real_malloc=reinterpret_cast<Malloc>(dlsym(h,"hipMalloc"));
  real_free=reinterpret_cast<Free>(dlsym(h,"hipFree"));
  real_info=reinterpret_cast<Info>(dlsym(h,"hipMemGetInfo"));
  if (real_malloc && real_free && real_info) { fprintf(stderr,"TRACE_HIP_PROVIDER %s\n",item->dlpi_name); return 1; }
  return 0;
}
static void resolve() {
  real_malloc = reinterpret_cast<Malloc>(dlsym(RTLD_NEXT,"hipMalloc"));
  real_free = reinterpret_cast<Free>(dlsym(RTLD_NEXT,"hipFree"));
  real_info = reinterpret_cast<Info>(dlsym(RTLD_NEXT,"hipMemGetInfo"));
  if (!real_malloc || !real_free || !real_info) {
    void* h=dlopen("/opt/rocm-6.3.4/lib/libamdhip64.so",RTLD_LAZY|RTLD_NOLOAD);
    if (h) {
      real_malloc=reinterpret_cast<Malloc>(dlsym(h,"hipMalloc"));
      real_free=reinterpret_cast<Free>(dlsym(h,"hipFree"));
      real_info=reinterpret_cast<Info>(dlsym(h,"hipMemGetInfo"));
    }
  }
  if (!real_malloc || !real_free || !real_info) dl_iterate_phdr(find_provider,nullptr);
  if (!real_malloc || !real_free || !real_info) { const char s[]="HIP allocation tracer could not resolve runtime\n"; write(2,s,sizeof(s)-1); _exit(127); }
}
static void emit(const char* op,void* p,size_t n,int rc,size_t before,size_t after,int ib,int ia) {
  const char* name=getenv("TM_HIP_ALLOC_TRACE"); if (!name || !*name) return;
  timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
  char b[512]; int len=snprintf(b,sizeof(b),"{\"event\":\"%s\",\"ptr\":\"%p\",\"requested_bytes\":%zu,\"rc\":%d,\"free_before\":%zu,\"free_after\":%zu,\"info_before_rc\":%d,\"info_after_rc\":%d,\"monotonic_ns\":%llu}\n",op,p,n,rc,before,after,ib,ia,(unsigned long long)ts.tv_sec*1000000000ULL+ts.tv_nsec);
  int fd=open(name,O_WRONLY|O_CREAT|O_APPEND,0600); if(fd>=0) { write(fd,b,len); close(fd); }
}
extern "C" int hipMalloc(void** p,size_t n) {
  pthread_once(&once,resolve); if(inside) return real_malloc(p,n); inside=1;
  size_t before=0,after=0,total=0; int ib=real_info(&before,&total); int rc=real_malloc(p,n); int ia=real_info(&after,&total);
  emit("malloc",rc==0&&p?*p:nullptr,n,rc,before,after,ib,ia); inside=0; return rc;
}
extern "C" int hipFree(void* p) {
  pthread_once(&once,resolve); if(inside) return real_free(p); inside=1;
  size_t before=0,after=0,total=0; int ib=real_info(&before,&total); int rc=real_free(p); int ia=real_info(&after,&total);
  emit("free",p,0,rc,before,after,ib,ia); inside=0; return rc;
}
