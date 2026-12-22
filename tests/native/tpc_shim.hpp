// The subset of TPC-C (Gaudi2's kernel language) that turbomace.gaudi's generators emit, in portable C++, so the
// generated kernels can run on a CPU (tests/support/tpc_kernels.py). Semantics as documented in gen_conv.py: a vector is
// 64 float32 lanes in 4 dual groups of 2 groups of 8. It checks results, not speed, VLM limits or instruction scheduling.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#define __local__
#define __global__
#define volatile  // only asks tpc-clang not to hoist loads of local memory

struct int5 {
    int v[5];
    int& operator[](int i) { return v[i]; }
    int operator[](int i) const { return v[i]; }
};
inline int5 operator+(int5 a, const int5& b) {
    for (int i = 0; i < 5; i++) a.v[i] += b.v[i];
    return a;
}

struct tensor {  // dims fastest first; 4-byte elements
    void* data;
    int64_t d0, d1;
};

inline int shim_space = 0;     // index-space members of the running kernel
inline int shim_bad_reads = 0;  // scalar loads outside their tensor: always a bug (vector loads give 0 there)
inline int5 get_index_space_offset() { return {{0, 0, 0, 0, 0}}; }
inline int5 get_index_space_size() { return {{shim_space, 1, 1, 1, 1}}; }

struct int64 {
    int32_t v[64];
};
struct uchar256 {
    uint8_t v[256];
};
struct float64 {
    float v[64];
    float64() { for (float& x : v) x = NAN; }  // a read before the first write shows up in the result
    float64(float x) { for (float& y : v) y = x; }
    float64(int x) : float64(float(x)) {}
    float64& operator+=(const float64& b) {
        for (int i = 0; i < 64; i++) v[i] += b.v[i];
        return *this;
    }
};
#define SHIM_OP(op)                                                    \
    inline float64 operator op(const float64& a, const float64& b) {   \
        float64 r;                                                     \
        for (int i = 0; i < 64; i++) r.v[i] = a.v[i] op b.v[i];        \
        return r;                                                      \
    }
SHIM_OP(+)
SHIM_OP(-)
SHIM_OP(*)
#undef SHIM_OP
inline float64 operator-(const float64& a) { return float64(-1.0f) * a; }
inline int64 operator>>(int64 a, int k) {
    for (int32_t& x : a.v) x >>= k;
    return a;
}
inline int64 operator-(int k, int64 a) {
    for (int32_t& x : a.v) x = k - x;
    return a;
}

template <class F>
float64 shim_map(const float64& a, F f) {
    float64 r;
    for (int i = 0; i < 64; i++) r.v[i] = f(a.v[i]);
    return r;
}
inline float64 exp_f32(const float64& a) { return shim_map(a, [](float x) { return std::exp(x); }); }
inline float64 reciprocal_f32(const float64& a) { return shim_map(a, [](float x) { return 1.0f / x; }); }
inline float64 rsqrt_f32(const float64& a) { return shim_map(a, [](float x) { return 1.0f / std::sqrt(x); }); }

// memory
inline void* gen_addr(const int5& c, const tensor& t) {
    static int32_t zero;
    if (c[0] < 0 || c[0] >= t.d0 || c[1] < 0 || c[1] >= t.d1) {
        shim_bad_reads++;
        zero = 0;
        return &zero;
    }
    return static_cast<char*>(t.data) + 4 * (c[1] * t.d0 + c[0]);
}
inline int s_i32_ld_g(const int* p) { return *p; }
inline float s_f32_ld_g(const float* p) { return *p; }

template <class V>
V shim_load(const int5& c, const tensor& t) {
    V r;
    std::memset(static_cast<void*>(&r), 0, sizeof r);
    if (c[1] < 0 || c[1] >= t.d1) return r;
    for (int i = 0; i < 64; i++)
        if (c[0] + i >= 0 && c[0] + i < t.d0)
            std::memcpy(reinterpret_cast<char*>(&r) + 4 * i, static_cast<char*>(t.data) + 4 * (c[1] * t.d0 + c[0] + i), 4);
    return r;
}
template <class V>
void shim_store(const int5& c, const tensor& t, const V& x) {
    if (c[1] < 0 || c[1] >= t.d1) return;
    for (int i = 0; i < 64; i++)
        if (c[0] + i >= 0 && c[0] + i < t.d0)
            std::memcpy(static_cast<char*>(t.data) + 4 * (c[1] * t.d0 + c[0] + i), reinterpret_cast<const char*>(&x) + 4 * i, 4);
}
inline float64 v_f32_ld_tnsr_b(const int5& c, const tensor& t) { return shim_load<float64>(c, t); }
inline uchar256 v_u8_ld_tnsr_b(const int5& c, const tensor& t) { return shim_load<uchar256>(c, t); }
inline void v_f32_st_tnsr(const int5& c, const tensor& t, const float64& x) { shim_store(c, t, x); }
inline void v_i32_st_tnsr(const int5& c, const tensor& t, const int64& x) { shim_store(c, t, x); }

// arithmetic; the trailing (income, predicate, polarity) are always "unconditional" in the generated code
inline float64 v_f32_mac_b(const float64& a, const float64& b, float64 acc, int, bool, bool) {
    for (int i = 0; i < 64; i++) acc.v[i] = std::fma(a.v[i], b.v[i], acc.v[i]);
    return acc;
}
inline float64 v_f32_sel_grt_f32_b(const float64& a, const float64& b, const float64& x, const float64& y) {
    float64 r;
    for (int i = 0; i < 64; i++) r.v[i] = a.v[i] > b.v[i] ? x.v[i] : y.v[i];
    return r;
}
inline float64 v_f32_sel_geq_f32_b(const float64& a, const float64& b, const float64& x, const float64& y) {
    float64 r;
    for (int i = 0; i < 64; i++) r.v[i] = a.v[i] >= b.v[i] ? x.v[i] : y.v[i];
    return r;
}
enum { SW_RZ = 1, SW_RHNE = 2 };
inline int64 v_convert_f32_to_i32_b(const float64& a, int mode, int, bool, bool) {
    int64 r;
    for (int i = 0; i < 64; i++) r.v[i] = int32_t(mode == SW_RZ ? std::trunc(a.v[i]) : std::nearbyint(a.v[i]));
    return r;
}
inline float64 v_convert_i32_to_f32_b(const int64& a, int, int, bool, bool) {
    float64 r;
    for (int i = 0; i < 64; i++) r.v[i] = float(a.v[i]);
    return r;
}

// lane moves
enum {
    SW_WR_LOWER_GROUP0 = 1 << 0, SW_WR_UPPER_GROUP0 = 1 << 1, SW_WR_LOWER_GROUP1 = 1 << 2, SW_WR_UPPER_GROUP1 = 1 << 3,
    SW_WR_LOWER_GROUP2 = 1 << 4, SW_WR_UPPER_GROUP2 = 1 << 5, SW_WR_LOWER_GROUP3 = 1 << 6, SW_WR_UPPER_GROUP3 = 1 << 7,
};
enum {
    SW_GROUP0_EN = 1 << 0, SW_GROUP1_EN = 1 << 1, SW_DUAL_GROUP0_EN = 1 << 2, SW_DUAL_GROUP1_EN = 1 << 3,
    SW_DUAL_GROUP2_EN = 1 << 4, SW_DUAL_GROUP3_EN = 1 << 5,
};
inline float64 v_f32_mov_dual_group_all_b(const float64& a, unsigned, int s0, int s1, int s2, int s3, int write,
                                          float64 income, bool, bool) {
    const int src[4] = {s0, s1, s2, s3};
    for (int g = 0; g < 8; g++)
        if (write >> g & 1)
            for (int i = 0; i < 8; i++) income.v[8 * g + i] = a.v[16 * src[g / 2] + 8 * (g % 2) + i];
    return income;
}
inline float64 v_f32_mov_group_b(const float64& a, unsigned, int sw, float64 income, bool, bool) {
    for (int g = 0; g < 8; g++)
        if ((sw >> (g % 2) & 1) && (sw >> (2 + g / 2) & 1))
            for (int i = 0; i < 8; i++) income.v[8 * g + i] = a.v[8 * (g ^ 1) + i];
    return income;
}
inline float64 v_f32_shuffle_b(const float64& a, const uchar256& p, int, float64 income, bool, bool) {
    for (int i = 0; i < 64; i++)
        if (p.v[4 * i] & 0x80) income.v[i] = a.v[i / 16 * 16 + (p.v[4 * i] & 7)];
    return income;
}
