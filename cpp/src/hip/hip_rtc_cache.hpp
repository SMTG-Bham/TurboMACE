#pragma once
// Separate AMD cache format; no CUDA dependency and no engine/default enablement.
#include "hip_rtc.hpp"
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace turbomace::hip_detail::rtc::cache {
// SHA-256 implementation reused from this repository's existing CUDA cache.
class Sha256 {
 public:
  Sha256() { reset(); }
  void reset() {
    static const uint32_t init[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    std::memcpy(h_, init, sizeof h_);
    len_ = 0;
    fill_ = 0;
  }
  void update(const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    len_ += uint64_t(n);
    while (n > 0) {
      const size_t take = std::min(n, size_t(64) - fill_);
      std::memcpy(buf_ + fill_, p, take);
      fill_ += take;
      p += take;
      n -= take;
      if (fill_ == 64) {
        block(buf_);
        fill_ = 0;
      }
    }
  }
  // length-prefixed field: no two different field sequences hash the same byte stream
  void field(const void* data, size_t n) {
    const uint64_t len = uint64_t(n);
    uint8_t le[8];
    for (int i = 0; i < 8; ++i) le[i] = uint8_t(len >> (8 * i));
    update(le, 8);
    update(data, n);
  }
  void field(const std::string& s) { field(s.data(), s.size()); }
  void field(const char* s) { field(s, s ? std::strlen(s) : 0); }
  void finish(uint8_t out[32]) {
    const uint64_t bits = len_ * 8;
    const uint8_t pad = 0x80;
    update(&pad, 1);
    const uint8_t zero = 0;
    while (fill_ != 56) update(&zero, 1);
    uint8_t be[8];
    for (int i = 0; i < 8; ++i) be[i] = uint8_t(bits >> (56 - 8 * i));
    update(be, 8);
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 4; ++j) out[4 * i + j] = uint8_t(h_[i] >> (24 - 8 * j));
  }

 private:
  static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void block(const uint8_t* b) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = uint32_t(b[4 * i]) << 24 | uint32_t(b[4 * i + 1]) << 16 | uint32_t(b[4 * i + 2]) << 8 | b[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], bb = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
      const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = bb;
      bb = a;
      a = t1 + t2;
    }
    h_[0] += a;
    h_[1] += bb;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += h;
  }
  uint32_t h_[8];
  uint64_t len_;
  uint8_t buf_[64];
  size_t fill_;
};

struct Key {
  uint8_t bytes[32]{};
  std::string hex() const {
    static constexpr char digits[]="0123456789abcdef";
    std::string text(64,'0');
    for(size_t i=0;i<32;++i){text[2*i]=digits[bytes[i]>>4];text[2*i+1]=digits[bytes[i]&15];}
    return text;
  }
};
inline std::string file_digest(const std::filesystem::path& path) {
  std::ifstream input(path,std::ios::binary);
  if(!input)throw std::runtime_error("cannot fingerprint HIP compiler dependency: "+path.string());
  Sha256 h;char block[65536];
  while(input){input.read(block,sizeof(block));const auto size=input.gcount();if(size)h.update(block,size_t(size));}
  if(!input.eof())throw std::runtime_error("failed fingerprinting HIP compiler dependency");
  Key key;h.finish(key.bytes);return key.hex();
}
// Filled from the pinned provider/dependency report. A version number alone is
// insufficient: HIPRTC API9.0 can be shared by distinct ROCm/compiler releases.
struct Fingerprints {
  std::string compiler, dependencies, runtime;
  void validate() const {
    for(const auto* value:{&compiler,&dependencies,&runtime})
      if(value->size()!=64 || value->find_first_not_of("0123456789abcdef")!=std::string::npos)
        throw std::invalid_argument("HIP cache requires explicit SHA256 compiler/dependency/runtime identities");
  }
};
inline Key key(const Request& request,int compiler_major,int compiler_minor,const Fingerprints& fingerprints) {
  fingerprints.validate();const auto flags=options(request);
  Sha256 h;
  h.field("turbomace-hiprtc-amd-hsa-object-v1");
  h.field("native-pointer-bits="+std::to_string(sizeof(void*)*8));
  h.field(std::to_string(compiler_major));h.field(std::to_string(compiler_minor));
  h.field(fingerprints.compiler);h.field(fingerprints.dependencies);h.field(fingerprints.runtime);
  h.field(std::to_string(request.runtime_abi));h.field(request.target);h.field(request.precision);
  h.field(request.name);h.field(request.source);
  h.field(std::to_string(request.headers.size()));
  for(const auto& header:request.headers){h.field(header.name);h.field(header.source);}
  h.field(std::to_string(flags.size()));for(const auto& flag:flags)h.field(flag);
  Key result;h.finish(result.bytes);return result;
}

class File {
 public:
  explicit File(int descriptor):fd(descriptor){}
  ~File(){if(fd>=0)::close(fd);}
  File(const File&)=delete;File& operator=(const File&)=delete;
  int fd;
};
inline bool read_all(int fd,void* destination,size_t bytes) {
  auto* at=static_cast<char*>(destination);
  while(bytes){const auto n=::read(fd,at,bytes);if(n<0 && errno==EINTR)continue;if(n<=0)return false;at+=n;bytes-=size_t(n);}
  return true;
}
inline bool write_all(int fd,const void* source,size_t bytes) {
  const auto* at=static_cast<const char*>(source);
  while(bytes){const auto n=::write(fd,at,bytes);if(n<0 && errno==EINTR)continue;if(n<=0)return false;at+=n;bytes-=size_t(n);}
  return true;
}

class Store {
 public:
  static constexpr uint64_t maximum_bytes=uint64_t(256)<<20;
  explicit Store(std::filesystem::path root):directory_(root.empty()?root:root/"hiprtc-v1") {
    if(!root.empty() && !root.is_absolute())throw std::invalid_argument("HIP cache root must be absolute");
  }
  std::filesystem::path path(const Key& key) const {return directory_/(key.hex()+".hsaco");}
  bool load(const Key& key,std::vector<char>& output) const noexcept {
    try {
      if(directory_.empty())return false;
      File file(::open(path(key).c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK));
      if(file.fd<0)return false;
      struct stat st{};unsigned char header[88]{};
      if(::fstat(file.fd,&st) || !S_ISREG(st.st_mode) || st.st_uid!=geteuid() || st.st_size<88 ||
         !read_all(file.fd,header,sizeof(header)) || std::memcmp(header,"TMHSAC01",8) ||
         header[8]!=1 || header[9] || header[10] || header[11] ||
         header[12] || header[13] || header[14] || header[15] || std::memcmp(header+24,key.bytes,32))return false;
      uint64_t bytes=0;for(int i=7;i>=0;--i)bytes=(bytes<<8)|header[16+i];
      if(bytes<64 || bytes>maximum_bytes || bytes!=uint64_t(st.st_size)-sizeof(header))return false;
      std::vector<char> candidate(static_cast<size_t>(bytes), char{});
      if(!read_all(file.fd,candidate.data(),candidate.size()))return false;
      Sha256 hash;hash.update(candidate.data(),candidate.size());uint8_t digest[32];hash.finish(digest);
      if(std::memcmp(digest,header+56,32))return false;
      validate_object(candidate);output.swap(candidate);return true;
    }catch(...){return false;} // Cache failure must remain a miss, not disable generic inference.
  }
  bool store(const Key& key,const std::vector<char>& image) const noexcept {
    std::filesystem::path temporary;
    try {
      if(directory_.empty() || image.size()>maximum_bytes)return false;
      validate_object(image);
      std::filesystem::path current;
      for(const auto& component:directory_){current/=component;if(::mkdir(current.c_str(),0700) && errno!=EEXIST)return false;}
      static std::atomic<uint64_t> serial{0};
      temporary=path(key).string()+".tmp."+std::to_string(getpid())+"."+std::to_string(serial.fetch_add(1));
      File file(::open(temporary.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600));
      if(file.fd<0)return false;
      unsigned char header[88]{};std::memcpy(header,"TMHSAC01",8);header[8]=1;
      uint64_t bytes=image.size();for(int i=0;i<8;++i){header[16+i]=uint8_t(bytes&255);bytes>>=8;}
      std::memcpy(header+24,key.bytes,32);Sha256 hash;hash.update(image.data(),image.size());hash.finish(header+56);
      const bool written=write_all(file.fd,header,sizeof(header)) && write_all(file.fd,image.data(),image.size()) && !::fsync(file.fd);
      const int descriptor=std::exchange(file.fd,-1);const bool closed=::close(descriptor)==0;
      if(!written || !closed || ::rename(temporary.c_str(),path(key).c_str())){::unlink(temporary.c_str());return false;}
      return true;
    }catch(...){if(!temporary.empty())::unlink(temporary.c_str());return false;}
  }
 private:
  std::filesystem::path directory_;
};

struct Prepared {CodeObject object;bool from_cache=false,stored=false;};
inline Prepared compile_cached(const std::shared_ptr<CompilerLibrary>& compiler,const Request& request,
                               const Fingerprints& fingerprints,const Store& cache,bool refresh=false) {
  if(!compiler)throw std::invalid_argument("HIPRTC compiler is unavailable");
  int major=0,minor=0;check(*compiler,compiler->api.version(&major,&minor),"cache compiler version");
  const auto identity=key(request,major,minor,fingerprints);
  Prepared prepared;
  prepared.object.identity={request.target,request.precision,compiler->provider,major,minor,request.runtime_abi,options(request)};
  if(!refresh && cache.load(identity,prepared.object.bytes)){prepared.from_cache=true;return prepared;}
  prepared.object=compile(compiler,request);
  prepared.stored=cache.store(identity,prepared.object.bytes);
  return prepared;
}

} // namespace turbomace::hip_detail::rtc::cache
