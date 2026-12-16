#pragma once
// Persistent on-disk cache of NVRTC cubins (compile_nvrtc in cuda_compile.hpp).
//
// Location: TM_KERNEL_CACHE if set and non-empty ("0" disables the cache), else $XDG_CACHE_HOME/turbomace/kernels,
// else $HOME/.cache/turbomace/kernels. One file per cubin, named by the SHA-256 of everything the cubin depends on
// (the key: cache-format version, NVRTC version, program name and source, header names and sources, every NVRTC
// option including the architecture). A file holds a header (magic, format, key, payload size, payload SHA-256)
// and the cubin. Files are written to a unique temporary name and renamed into place, so concurrent processes,
// MPI ranks and the parallel Symcon compiles never see a partial file. Any failure (missing directory, short or
// corrupt file, a key or checksum mismatch, an I/O error) is a miss: the caller compiles and overwrites. The
// cache never makes the engine fail.

#include <nvrtc.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#define TM_KERNEL_CACHE_POSIX 1
#endif

#include "cuda_nvrtc.hpp"
#include "turbomace/env.hpp"

namespace turbomace::cuda_detail::kernel_cache {

// Bump whenever the file layout or the key derivation changes, or when a cubin could change without any change to
// the key's inputs (source, headers, options, NVRTC version).
constexpr uint32_t kFormat = 1;
constexpr char kMagic[8] = {'T', 'M', 'K', 'C', 'U', 'B', 'N', '\0'};

// ---------------------------------------------------------------- SHA-256 (FIPS 180-4)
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
  uint8_t digest[32];
  std::string hex() const {
    static const char* x = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
      s[2 * i] = x[digest[i] >> 4];
      s[2 * i + 1] = x[digest[i] & 15];
    }
    return s;
  }
};

inline Key make_key(const std::string& source, const char* name, const char* const* header_names,
                    const char* const* header_sources, int n_headers, const char* const* options, int n_options) {
  Sha256 h;
  h.field("turbomace-nvrtc-cubin");
  const uint32_t fmt = kFormat;
  h.field(&fmt, sizeof fmt);
  int major = 0, minor = 0;
  if (const cuda_detail::NvrtcApi* api = cuda_detail::nvrtc_api()) api->version(&major, &minor);
  const int32_t ver[2] = {major, minor};
  h.field(ver, sizeof ver);
  h.field(name);
  h.field(source);
  const int32_t nh = n_headers;
  h.field(&nh, sizeof nh);
  for (int i = 0; i < n_headers; ++i) {
    h.field(header_names[i]);
    h.field(header_sources[i]);
  }
  const int32_t no = n_options;
  h.field(&no, sizeof no);
  for (int i = 0; i < n_options; ++i) h.field(options[i]);
  Key k;
  h.finish(k.digest);
  return k;
}

// Cache directory, or "" when the cache is disabled or no location is known. Read on every call (cheap), so a
// process can change TM_KERNEL_CACHE between engines (tests do).
inline std::string directory() {
#if defined(TM_KERNEL_CACHE_POSIX)
  if (const char* v = std::getenv("TM_KERNEL_CACHE"); v && *v) return std::string(v) == "0" ? std::string() : v;
  if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x == '/') return std::string(x) + "/turbomace/kernels";
  if (const char* h = std::getenv("HOME"); h && *h) return std::string(h) + "/.cache/turbomace/kernels";
#endif
  return std::string();
}

inline void debug(const char* what, const std::string& detail) {
  if (env_flag("TM_DEBUG")) fprintf(stderr, "turbomace: kernel cache: %s %s\n", what, detail.c_str());
}

#if defined(TM_KERNEL_CACHE_POSIX)
// mkdir -p with mode 0700 for every directory it creates; true when `dir` exists as a directory afterwards
inline bool make_dirs(const std::string& dir) {
  struct stat st;
  if (stat(dir.c_str(), &st) == 0) return S_ISDIR(st.st_mode);
  for (size_t pos = 1; pos <= dir.size(); ++pos) {
    if (pos != dir.size() && dir[pos] != '/') continue;
    const std::string part = dir.substr(0, pos);
    if (mkdir(part.c_str(), 0700) != 0 && errno != EEXIST) return false;
  }
  return stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

struct FileHeader {
  char magic[8];
  uint32_t format;
  uint32_t reserved;
  uint64_t size;
  uint8_t key[32];
  uint8_t payload_sha[32];
};
static_assert(sizeof(FileHeader) == 88, "kernel cache header layout");

inline bool read_all(int fd, void* dst, size_t n) {
  auto* p = static_cast<char*>(dst);
  while (n > 0) {
    const ssize_t r = ::read(fd, p, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    p += r;
    n -= size_t(r);
  }
  return true;
}

inline bool write_all(int fd, const void* src, size_t n) {
  const auto* p = static_cast<const char*>(src);
  while (n > 0) {
    const ssize_t r = ::write(fd, p, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    p += r;
    n -= size_t(r);
  }
  return true;
}
#endif

// Cached cubin for `key` into `cubin`; false (and `cubin` untouched) on any miss or error.
inline bool load(const Key& key, std::vector<char>& cubin, const char* suffix = ".cubin", size_t expected = 0) {
#if defined(TM_KERNEL_CACHE_POSIX)
  try {
    const std::string dir = directory();
    if (dir.empty()) return false;
    const std::string path = dir + "/" + key.hex() + suffix;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct Closer {
      int fd;
      ~Closer() { ::close(fd); }
    } closer{fd};
    struct stat st;
    FileHeader hd;
    if (fstat(fd, &st) != 0 || size_t(st.st_size) < sizeof hd || !read_all(fd, &hd, sizeof hd) ||
        std::memcmp(hd.magic, kMagic, sizeof kMagic) != 0 || hd.format != kFormat ||
        std::memcmp(hd.key, key.digest, 32) != 0 || hd.size == 0 || (expected && hd.size != expected) ||
        hd.size != uint64_t(st.st_size) - sizeof hd) {
      debug("ignoring invalid file", path);
      return false;
    }
    std::vector<char> data(size_t(hd.size));
    if (!read_all(fd, data.data(), data.size())) {
      debug("ignoring unreadable file", path);
      return false;
    }
    Sha256 h;
    h.update(data.data(), data.size());
    uint8_t sha[32];
    h.finish(sha);
    if (std::memcmp(sha, hd.payload_sha, 32) != 0) {
      debug("ignoring corrupt file", path);
      return false;
    }
    cubin.swap(data);
    return true;
  } catch (...) {  // allocation failure: a miss
    return false;
  }
#else
  (void)key;
  (void)cubin;
  return false;
#endif
}

// Is there a file for `key` (not validated: load decides)?
inline bool exists(const Key& key) {
#if defined(TM_KERNEL_CACHE_POSIX)
  const std::string dir = directory();
  if (dir.empty()) return false;
  struct stat st;
  return ::stat((dir + "/" + key.hex() + ".cubin").c_str(), &st) == 0;
#else
  (void)key;
  return false;
#endif
}

// Store `cubin` under `key` (atomically: unique temporary file, then rename); false on any error (ignored by
// the caller).
inline bool store(const Key& key, const std::vector<char>& cubin, const char* suffix = ".cubin") {
#if defined(TM_KERNEL_CACHE_POSIX)
  try {
    if (cubin.empty()) return false;
    const std::string dir = directory();
    if (dir.empty()) return false;
    if (!make_dirs(dir)) {
      debug("cannot create directory", dir);
      return false;
    }
    static std::atomic<unsigned> counter{0};
    const std::string path = dir + "/" + key.hex() + suffix;
    const std::string tmp = path + ".tmp." + std::to_string(long(getpid())) + "." + std::to_string(counter++) +
                            "." + std::to_string(uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()));
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
      debug("cannot write", tmp);
      return false;
    }
    FileHeader hd{};
    std::memcpy(hd.magic, kMagic, sizeof kMagic);
    hd.format = kFormat;
    hd.size = uint64_t(cubin.size());
    std::memcpy(hd.key, key.digest, 32);
    Sha256 h;
    h.update(cubin.data(), cubin.size());
    h.finish(hd.payload_sha);
    const bool ok = write_all(fd, &hd, sizeof hd) && write_all(fd, cubin.data(), cubin.size());
    if (::close(fd) != 0 || !ok || ::rename(tmp.c_str(), path.c_str()) != 0) {
      ::unlink(tmp.c_str());
      debug("cannot write", path);
      return false;
    }
    debug("stored", path);
    return true;
  } catch (...) {
    return false;
  }
#else
  (void)key;
  (void)cubin;
  return false;
#endif
}

}  // namespace turbomace::cuda_detail::kernel_cache
