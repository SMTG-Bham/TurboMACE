#pragma once
// Products of the linear layers on tcgen05.mma, the tensor-core instruction of data-centre Blackwell cards (compute
// capability 10.0: B200, GB200; 10.3: B300, GB300). Plain fp32 on these cards; the kernel is compiled at run time.
//
// y = sum over terms of x w, closer to fp64 than an fp32 sum, from fp16 products.
//
// The split. Input k is multiplied by f[k] and row k of the weights divided by it, f a power of two that puts the
// largest weight of each row in [2^8, 2^9). Each row of x is then scaled by a power of two that puts its largest value
// in [2^7, 2^8). Both are written as three fp16 numbers, a = a0 + a1 + a2: a0 the nearest whole number, a1 the nearest
// multiple of 2^-12 to the rest (at most a half), a2 what is left (at most 2^-13, in fp16). Three sums per output:
//     S0 = a0 b0,   S1 = a1 b0 + a0 b1,   S2 = a2 b0 + a1 b1 + a0 b2.
// S0 adds at most 128 whole numbers of at most 2^17, so it has no rounding error. That matters, because tcgen05 rounds
// every sum towards zero, an error of one sign that would add up over the atoms (with 192 inputs 2^24 could be passed,
// but only by inputs and weights that are all as large as the largest). The errors of S1 and S2 are far below fp32's.
//
// The kernel. One block per SM. Its warps have three jobs, which run at the same time and hand tiles of rows on
// through barriers:
// - 8 warps load rows of x into registers, two tiles ahead, split them and write them to one of two buffers in shared
//   memory;
// - one thread starts the products of a tile, weights (in shared memory for as long as they are needed) times rows,
//   into one of two sets of sums in tensor memory. The rows' three parts lie behind one another, so that three
//   instructions per 16 inputs do all six products;
// - 4 warps read the sums, scale and add them, and write the outputs. Tensor memory holds outputs x rows, so a warp
//   writes whole cache lines.
// With several terms per output the weights change from step to step, 64 inputs at a time. The result of a row depends
// on nothing but that row: not on the number of blocks, nor on the other rows.
#include <string>

namespace turbomace::tc5 {
#define TM_TC5_TYPES                                                                                                    \
  constexpr int COLS = 128, MAXSEG = 32, MAXTERM = 64;                                                                  \
  constexpr int HALF = 3 * COLS * 128; /* bytes of the weights of 64 inputs */                                          \
  constexpr int XTOP = 7, WTOP = 8;    /* the scaled inputs and weights are below 2^(TOP + 1) */                        \
  struct Term {                                                                                                         \
    const float* x;         /* rows of k inputs, stride floats apart */                                                 \
    const unsigned char* w; /* the weights as they lie in shared memory, k / 64 halves (k_tc5_pack) */                  \
    const float* f;         /* [k] the inputs' factors */                                                               \
    int stride, k;                                                                                                      \
  };                                                                                                                    \
  struct Seg {                                                                                                          \
    float* y;          /* rows of cols outputs, stride floats apart */                                                  \
    const float* bias; /* [cols] or null */                                                                             \
    const float* rs;   /* Args::scaled: the divisor of row r is sa rs[r / rd] + sb */                                   \
    int rows, cols, stride, t0, nt, rd;                                                                                 \
  };                                                                                                                    \
  struct Args {                                                                                                         \
    int nseg, ncta;                                                                                                     \
    int acc;    /* add to y (TC5_MULTI or 192 inputs) */                                                                \
    int scaled; /* a folded node_div, with its bits: 1 the sums and their bias (not with acc), 2 the rows of x */       \
    float sa, sb;                                                                                                       \
    Seg s[MAXSEG];                                                                                                      \
    Term t[MAXTERM];                                                                                                    \
  };
TM_TC5_TYPES
constexpr int THREADS = (8 + 4 + 1) * 32;
constexpr int rows_per_tile(int k) { return k == 192 ? 32 : 64; }
constexpr int shared_bytes(int k) { return k / 64 * HALF + 2 * (k / 64 * 3 * rows_per_tile(k) * 128) + 8 * rows_per_tile(k) * 8 + 128; }

#define TM_TC5_TEXT(...) #__VA_ARGS__
#define TM_TC5_EXPAND(...) TM_TC5_TEXT(__VA_ARGS__)
inline constexpr char kernel_types[] = TM_TC5_EXPAND(TM_TC5_TYPES);
// TC5_K: inputs per term, at most (128 or 192); TC5_MULTI: outputs with more than one term
inline constexpr char kernel_source[] = R"TM_TC5(
#define DI __device__ __forceinline__
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned char byte;
constexpr int H = TC5_K / 64;                  // halves: 64 inputs each
constexpr int ROWS = TC5_K == 192 ? 32 : 64;   // rows per tile
constexpr int LW = 8, SW = 4, RW = ROWS / LW;  // loading and storing warps, rows per loading warp
constexpr int WB = COLS * 128;                 // one part of the weights of a half
constexpr int XB = ROWS * 128;                 // one part of a tile's half
constexpr int XBUF = H * 3 * XB;
constexpr int TMC = ROWS * 3;                  // columns of tensor memory per set of sums

DI unsigned saddr(const void* p) { return unsigned(__cvta_generic_to_shared(p)); }
// operand descriptor: K-major, 128-byte swizzle (bits 4-6 of an address take the exclusive or with bits 7-9), 1 KB
// between groups of 8 rows; + 2 per step of 16 inputs
DI u64 opd(unsigned a) { return u64(a >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61); }
// fp16 operands, fp32 sums, COLS x n
DI unsigned idesc(int n) { return (1u << 4) | (unsigned(n >> 3) << 17) | (unsigned(COLS >> 4) << 24); }
DI void mma(unsigned d, u64 a, u64 b, unsigned id, unsigned acc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0; tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"(acc) : "memory");
}
DI void commit(u64* m) { asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(saddr(m)) : "memory"); }
DI void mb_init(u64* m, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(saddr(m)), "r"(n) : "memory"); }
DI void mb_arrive(u64* m) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(saddr(m)) : "memory"); }
DI void mb_wait(u64* m, unsigned parity) {
  asm volatile("{ .reg .pred p;\nWAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT;\n}" :: "r"(saddr(m)), "r"(parity) : "memory");
}
DI void bulk(unsigned d, const void* s, int n, u64* m) {  // one thread: n bytes to shared memory, m completes with them
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(saddr(m)), "r"(n) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(d), "l"(s), "r"(n), "r"(saddr(m)) : "memory");
}
DI void tm_alloc(unsigned* dst, int cols) { asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(saddr(dst)), "r"(cols) : "memory"); }
DI void tm_free(unsigned a, int cols) {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(a), "r"(cols) : "memory");
}
// the warp's 32 outputs (its quarter of tensor memory) of 16 or 8 rows; tm_wait before the values are used
DI void tm_ld16(float* v, unsigned a) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]),
                 "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]) : "r"(a) : "memory");
}
DI void tm_ld8(float* v, unsigned a) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]) : "r"(a) : "memory");
}
DI void tm_wait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
DI void fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
DI void fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
DI void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DI unsigned wmax(unsigned x) { unsigned r; asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(x)); return r; }
DI unsigned half2(float lo, float hi) { unsigned r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DI float abs4(float4 x) { return fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))); }
DI float4 all4(float x) { return make_float4(x, x, x, x); }
DI float4 mul4(float4 x, float4 f) { return make_float4(x.x * f.x, x.y * f.y, x.z * f.z, x.w * f.w); }

template <int N> struct Way { static constexpr int value = N; };
// The tiles times terms of this block's share, in order
struct Jobs {
  const Args& a;
  int w0, w1, at, si, tile, hi, term;
  bool ok;
  DI Jobs(const Args& a_) : a(a_), at(0), si(-1), tile(0), hi(0), term(0), ok(true) {
    i64 total = 0;
    for (int i = 0; i < a.nseg; ++i) total += i64((a.s[i].rows + ROWS - 1) / ROWS) * a.s[i].nt;
    w0 = int(total * blockIdx.x / a.ncta);
    w1 = int(total * (blockIdx.x + 1) / a.ncta);
    seg();
  }
  DI void seg() {
    for (;;) {
      if (++si >= a.nseg) { ok = false; return; }
      const int nt = a.s[si].nt, tiles = (a.s[si].rows + ROWS - 1) / ROWS;
      tile = min(tiles, max(0, (w0 - at + nt - 1) / nt));
      hi = min(tiles, max(0, (w1 - at + nt - 1) / nt));
      at += tiles * nt;
      term = 0;
      if (tile < hi) return;
    }
  }
  DI void next() {
    if (ok && ++term >= a.s[si].nt) {
      term = 0;
      if (++tile >= hi) seg();
    }
  }
  DI const Term& t() const { return a.t[a.s[si].t0 + term]; }
};

// four inputs of a row, scaled by g: the three parts into the blocks at p
DI void split4(byte* p, float4 x, float g) {
  const float c0 = 12582912.f, c1 = 3072.f;  // rounding to whole numbers and to multiples of 2^-12
  const float y[4] = {x.x * g, x.y * g, x.z * g, x.w * g};
  float h[4], t[4], r[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    h[q] = (y[q] + c0) - c0;
    r[q] = y[q] - h[q];
    t[q] = (r[q] + c1) - c1;
    r[q] = r[q] - t[q];
  }
  *reinterpret_cast<uint2*>(p) = make_uint2(half2(h[0], h[1]), half2(h[2], h[3]));
  *reinterpret_cast<uint2*>(p + XB) = make_uint2(half2(t[0], t[1]), half2(t[2], t[3]));
  *reinterpret_cast<uint2*>(p + 2 * XB) = make_uint2(half2(r[0], r[1]), half2(r[2], r[3]));
}

extern "C" __global__ void __launch_bounds__((LW + SW + 1) * 32, 1) tc5_linear(const __grid_constant__ Args a) {
  extern __shared__ __align__(1024) byte sm[];
  byte* const Xs = sm + H * HALF;
  float2* const us = reinterpret_cast<float2*>(Xs + 2 * XBUF);  // [job % 8][row]: one over the row's scale, what its sum is multiplied by
  u64* const mb = reinterpret_cast<u64*>(us + 8 * ROWS);
  u64 *const full = mb, *const done = mb + 2, *const read = mb + 4;  // per buffer: rows here, products done, sums read
  u64 *const half = mb + 6, *const here = mb + 6 + H;                // per half of the weights: no longer needed, arrived
  unsigned* const tmp = reinterpret_cast<unsigned*>(mb + 6 + 2 * H);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (warp == LW + SW) {
    tm_alloc(tmp, 512);
    if (lane == 0) {
      for (int i = 0; i < 2; ++i) { mb_init(full + i, LW); mb_init(done + i, 1); mb_init(read + i, SW); }
      for (int h = 0; h < H; ++h) { mb_init(half + h, 1); mb_init(here + h, 1); }
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  const unsigned tm = *tmp;
  Jobs q(a);
  if (warp < LW) {
    // ---------------- inputs: global memory -> registers -> split -> shared memory
    float4 v[2][RW], v2[2][RW / 2];  // inputs 0-127 of a row per warp; inputs 128-191 of two rows
    float rho[2] = {};
    const float* fac[2] = {nullptr, nullptr};
    int kf[2] = {0, 0};
    bool live[2] = {false, false};
    struct Src { const float* x; const float* rs; int r0, rows, limit, limit2, stride, rd; } src = {};
    auto take = [&](int s) {  // the next job goes to registers s
      live[s] = q.ok;
      if (!q.ok) return false;
      const Term& T = q.t();
      const Seg& S = a.s[q.si];
      src.stride = T.stride; src.r0 = q.tile * ROWS + warp * RW; src.rs = S.rs; src.rd = S.rd;
      src.x = T.x + i64(src.r0) * T.stride + lane * 4;
      src.rows = S.rows - src.r0;
      src.limit = lane * 4 < T.k ? src.rows : 0;  // this warp's rows that this lane reads
      src.limit2 = T.k > 128 ? src.rows : 0;
      fac[s] = T.f; kf[s] = T.k;
      q.next();
      return true;
    };
    auto row = [&](int i) { return i < src.limit ? *reinterpret_cast<const float4*>(src.x + i64(i) * src.stride) : make_float4(0, 0, 0, 0); };
    auto row2 = [&](int i) {
      const int r = 2 * i + (lane >> 4);
      return r < src.limit2 ? *reinterpret_cast<const float4*>(src.x + i64(r) * src.stride + 128 - (lane & 16) * 4) : make_float4(0, 0, 0, 0);
    };
    auto divisor = [&](int s) {
      if (a.scaled && lane < RW) rho[s] = lane < src.rows ? src.rs[(src.r0 + lane) / src.rd] : 0.f;
    };
    for (int s = 0; s < 2; ++s)
      if (take(s)) {
#pragma unroll
        for (int i = 0; i < RW; ++i) v[s][i] = row(i);
        if (H == 3)
#pragma unroll
          for (int i = 0; i < RW / 2; ++i) v2[s][i] = row2(i);
        divisor(s);
      }
    auto split = [&](int s, int j) {  // job j from registers s, which then take job j + 2
      const float4 zero = make_float4(0, 0, 0, 0);
      const float4* const ff = reinterpret_cast<const float4*>(fac[s]);
      const float4 f = lane * 4 < kf[s] ? ff[lane] : zero;
      const float4 f2 = H == 3 && kf[s] > 128 ? ff[32 + (lane & 15)] : zero;
      const float inv = a.scaled ? 1.f / (a.sa * rho[s] + a.sb) : 1.f;  // (lane i: of this warp's row i)
      const bool more = take(s);
      if (j > 1) mb_wait(done + s, ((j >> 1) - 1) & 1);  // the buffer is free
      byte* const X = Xs + s * XBUF;
      float2* const u = us + (j & 7) * ROWS + warp * RW;
      float4 y2 = zero;
#pragma unroll
      for (int i = 0; i < RW; ++i) {
        float4 y = mul4(v[s][i], f);
        if (a.scaled == 2) y = mul4(y, all4(__shfl_sync(~0u, inv, i)));
        v[s][i] = more ? row(i) : zero;
        float m = abs4(y);
        const bool own = H == 3 && (lane >> 4) == (i & 1);
        if (H == 3) {
          if (!(i & 1)) {
            y2 = mul4(v2[s][i / 2], f2);
            if (a.scaled == 2) y2 = mul4(y2, all4(__shfl_sync(~0u, inv, i + (lane >> 4))));
            v2[s][i / 2] = more ? row2(i / 2) : zero;
          }
          if (own) m = fmaxf(m, abs4(y2));
        }
        // the row's largest value is in [2^(e - 127), 2^(e - 126))
        const unsigned e = min(max(wmax(__float_as_uint(m)) >> 23, 40u), 250u);
        const float g = __uint_as_float((254u + XTOP - e) << 23);
        const int r = warp * RW + i, o = r * 128 + (((lane & 15) * 8) ^ ((r & 7) << 4));
        split4(X + (lane >> 4) * 3 * XB + o, y, g);
        if (own) split4(X + 2 * 3 * XB + o, y2, g);
        if (lane == i) u[i] = make_float2(__uint_as_float((e - XTOP) << 23), a.scaled == 1 ? inv : 1.f);
      }
      if (more) divisor(s);
      fence_async();
      __syncwarp();
      if (lane == 0) mb_arrive(full + s);
    };
    for (int j = 0;; j += 2) {
      if (!live[0]) break;
      split(0, j);
      if (!live[1]) break;
      split(1, j + 1);
    }
  } else if (warp < LW + SW) {
    // ---------------- sums: tensor memory -> registers -> global memory
    const int out = (warp - LW) * 32 + lane;
    constexpr bool SUM = TC5_MULTI || TC5_K == 192;  // outputs are sums over terms, or added to y
    float acc[SUM ? ROWS : 1];
    for (int j = 0; q.ok; ++j, q.next()) {
      const int b = j & 1;
      const Seg& S = a.s[q.si];
      const int r0 = q.tile * ROWS, rows = out < S.cols ? min(S.rows - r0, ROWS) : 0;
      const float bias = S.bias && rows > 0 ? S.bias[out] : 0.f;
      float* const y = S.y + i64(r0) * S.stride + out;
      const i64 stride = S.stride;
      if constexpr (SUM) {
        if (q.term == 0) {
          if (a.acc && rows > 0) {  // (read before the sums are there: one wait for all rows)
            const float* p = y;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
              acc[r] = *p;
              if (r + 1 < rows) p += stride;
            }
          } else {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
          }
        }
      }
      mb_wait(done + b, (j >> 1) & 1);
      fence_after();
      const unsigned d = tm + b * TMC + (unsigned((warp - LW) * 32) << 16);
      const float4* const u = reinterpret_cast<const float4*>(us + (j & 7) * ROWS);
      // (how: 0 only add a term, 1 write a full tile of 128 dense outputs, 2 any other tile)
      auto pass = [&](auto how) {
        constexpr int HOW = decltype(how)::value;
        constexpr int G = TC5_MULTI ? 8 : 16;  // rows at a time
#pragma unroll
        for (int g = 0; g < ROWS; g += G) {
          float s0[G], s1[G], s2[G];
          if constexpr (TC5_MULTI) { tm_ld8(s0, d + g); tm_ld8(s1, d + g + ROWS); tm_ld8(s2, d + g + 2 * ROWS); }
          else { tm_ld16(s0, d + g); tm_ld16(s1, d + g + ROWS); tm_ld16(s2, d + g + 2 * ROWS); }
          tm_wait();
          if (g == ROWS - G) { fence_before(); __syncwarp(); if (lane == 0) mb_arrive(read + b); }
#pragma unroll
          for (int n = 0; n < G; n += 2) {
            const float4 w = u[(g + n) / 2];
            const float c[2] = {w.x, w.z}, inv[2] = {w.y, w.w};
#pragma unroll
            for (int l = 0; l < 2; ++l) {
              const int r = g + n + l;
              const float s = s0[n + l] + (s1[n + l] + s2[n + l]);
              float z;
              if constexpr (SUM) z = acc[r] = fmaf(s, c[l], acc[r]);
              else z = s * c[l];
              if constexpr (HOW == 1) y[r * 128] = z * inv[l];
              if constexpr (HOW == 2) {
                z = (z + bias) * inv[l];
                if (r < rows) y[r * stride] = z;
              }
            }
          }
        }
      };
      if (TC5_MULTI && q.term < S.nt - 1) pass(Way<0>());
      else if (S.rows - r0 >= ROWS && S.cols == 128 && stride == 128 && !S.bias) pass(Way<1>());
      else pass(Way<2>());
    }
  } else if (lane == 0) {
    // ---------------- products
    const unsigned sb = saddr(sm), sx = saddr(Xs);
    unsigned nb[H] = {}, nc = 0;  // loads of each half so far, changes of the weights
    bool fresh = true;            // the next products are the first with their weights
    const byte* w = nullptr;
    int k = 0;
    auto load = [&] {
#pragma unroll
      for (int h = 0; h < H; ++h) {
        if (nc) mb_wait(half + h, (nc - 1) & 1);
        if (h * 64 < k) { bulk(sb + h * HALF, w + h * HALF, HALF, here + h); ++nb[h]; }
      }
      fresh = true;
    };
    if (q.ok) { w = q.t().w; k = q.t().k; load(); }
    for (int j = 0; q.ok; ++j) {
      const int b = j & 1, kj = k;
      q.next();
      const bool change = q.ok && q.t().w != w;
      mb_wait(full + b, (j >> 1) & 1);
      if (j > 1) mb_wait(read + b, ((j >> 1) - 1) & 1);
      if (fresh) {
#pragma unroll
        for (int h = 0; h < H; ++h) if (h * 64 < kj) mb_wait(here + h, (nb[h] - 1) & 1);
        fresh = false;
      }
      fence_after();
      const unsigned d = tm + b * TMC;
#pragma unroll
      for (int h = 0; h < H; ++h) {
        if (h * 64 < kj) {
          const u64 x = opd(sx + b * XBUF + h * 3 * XB), b0 = opd(sb + h * HALF), b1 = opd(sb + h * HALF + WB), b2 = opd(sb + h * HALF + 2 * WB);
#pragma unroll
          for (int s = 0; s < 8; s += 2) {
            mma(d, b0 + s, x + s, idesc(3 * ROWS), h + s > 0);
            mma(d + ROWS, b1 + s, x + s, idesc(2 * ROWS), 1);
            mma(d + 2 * ROWS, b2 + s, x + s, idesc(ROWS), 1);
          }
        }
        if (change) commit(half + h);
      }
      commit(done + b);
      if (change) { ++nc; w = q.t().w; k = q.t().k; load(); }
    }
  }
  __syncthreads();
  if (warp == LW + SW) tm_free(tm, 512);
}
)TM_TC5";

inline std::string program(int k, bool multi) {
  return "#define TC5_K " + std::to_string(k) + "\n#define TC5_MULTI " + (multi ? "1" : "0") + "\n" + kernel_types + "\n" + kernel_source;
}
}  // namespace turbomace::tc5
