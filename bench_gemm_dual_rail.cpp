/**
 * @file bench_gemm_dual_rail.cpp
 * @brief Cross-Architecture GEMM Benchmark: Binary INT8 vs Dual-Rail (P, N) + Harley-Seal CSA
 *
 * Compares across ARM64 NEON and x86_64 AVX2 (with portable MSVC / Clang / GCC support):
 *   1. INT8 SIMD Baseline (1x1): NEON vdotq_s32 / AVX2 vpmaddubsw
 *   2. Dual-Rail Direct POPCNT (1x1, Kernel-Only & End-to-End): scalar POPCNT (ARM64) / AVX2 vpshufb
 *   3. Dual-Rail Harley-Seal 3:2 CSA (1x1, Kernel-Only & End-to-End): 64-bit CSA / AVX2 256-bit CSA
 *   4. INT8 SIMD Register-Tiled: 4x4 (ARM64 NEON vdotq_s32) / 2x4 (x86_64 AVX2 vpmaddubsw)
 *   5. Dual-Rail Register-Tiled: 4x4 (ARM64 NEON vcntq_u8) / 2x4 (x86_64 AVX2 vpshufb)
 *   6. Optional AVX-512 Suite (when compiled with AVX512F/BW/VPOPCNTDQ + VNNI):
 *      vpdpbusd INT8 vs vpopcntq + vpternlogq Dual-Rail (1x1 and 4x4 ZMM tiled) + 64-bit mask packer
 *
 * Evaluates both M=256, K=512, N=256 and wider K (M=256, K=4096, N=256) on T x T inputs {-1, 0, +1}.
 */

#include <algorithm>
#if (defined(__cplusplus) && __cplusplus >= 202002L) || (defined(_MSVC_LANG) && _MSVC_LANG >= 202002L)
#  include <bit>
#  define DR_HAS_STD_POPCOUNT 1
#else
#  define DR_HAS_STD_POPCOUNT 0
#endif
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#if defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64)
#  define DR_ARCH_ARM64 1
#  include <arm_neon.h>
#else
#  define DR_ARCH_ARM64 0
#endif

#if defined(__x86_64__) || defined(_M_X64)
#  define DR_ARCH_X64 1
#  if defined(__AVX2__)
#    define DR_HAVE_AVX2 1
#    include <immintrin.h>
#  else
#    define DR_HAVE_AVX2 0
#  endif
#  if DR_HAVE_AVX2 && defined(__AVX512F__) && defined(__AVX512BW__)
#    define DR_HAVE_AVX512_BW 1
#  else
#    define DR_HAVE_AVX512_BW 0
#  endif
#  if DR_HAVE_AVX512_BW && defined(__AVX512VPOPCNTDQ__)
#    define DR_HAVE_AVX512_POPCNT 1
#  else
#    define DR_HAVE_AVX512_POPCNT 0
#  endif
#  if DR_HAVE_AVX512_BW && defined(__AVX512VNNI__)
#    define DR_HAVE_AVX512_VNNI 1
#  else
#    define DR_HAVE_AVX512_VNNI 0
#  endif
#else
#  define DR_ARCH_X64 0
#  define DR_HAVE_AVX2 0
#  define DR_HAVE_AVX512_BW 0
#  define DR_HAVE_AVX512_POPCNT 0
#  define DR_HAVE_AVX512_VNNI 0
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#  include <intrin.h>
template <typename T>
static inline void clobberMemory(const T* ptr) noexcept {
    _ReadWriteBarrier();
    volatile T sink = ptr[0];
    (void)sink;
}
#else
template <typename T>
static inline void clobberMemory(const T* ptr) noexcept {
    asm volatile("" : : "r"(ptr) : "memory");
}
#endif

static inline int popcnt64(uint64_t x) noexcept {
#if DR_HAS_STD_POPCOUNT
    return std::popcount(x);
#elif defined(_MSC_VER) && defined(_M_X64)
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}

static inline int64_t dual_rail_word_dot(uint64_t ap, uint64_t an,
                                         uint64_t bp, uint64_t bn) noexcept {
    const uint64_t pp = (ap & bp) | (an & bn);
    const uint64_t np = (ap & bn) | (an & bp);
    return static_cast<int64_t>(popcnt64(pp)) - static_cast<int64_t>(popcnt64(np));
}

#if DR_ARCH_ARM64 || DR_HAVE_AVX2
static inline int64_t dual_rail_row_dot(const uint64_t* aP, const uint64_t* aN,
                                        const uint64_t* bP, const uint64_t* bN,
                                        size_t words) noexcept {
    int64_t sum = 0;
    for (size_t w = 0; w < words; ++w) {
        sum += dual_rail_word_dot(aP[w], aN[w], bP[w], bN[w]);
    }
    return sum;
}
#endif

// Standard SoA dual-rail matrix layout: row-major rows x k_words contiguous uint64_t planes.
struct DualRailMatrix {
    size_t rows{0};
    size_t words_per_row{0};
    std::vector<uint64_t> P;
    std::vector<uint64_t> N;

    void resize(size_t r, size_t w) {
        rows = r;
        words_per_row = w;
        P.assign(r * w, 0ULL);
        N.assign(r * w, 0ULL);
    }

    inline const uint64_t* rowP(size_t r) const noexcept { return &P[r * words_per_row]; }
    inline const uint64_t* rowN(size_t r) const noexcept { return &N[r * words_per_row]; }
    inline uint64_t* rowP(size_t r) noexcept { return &P[r * words_per_row]; }
    inline uint64_t* rowN(size_t r) noexcept { return &N[r * words_per_row]; }
};

// ==============================================================================
// 1. SIMD Packers: int8_t[64] in {-1, 0, +1} -> (uint64_t P, uint64_t N)
// ==============================================================================

static inline void pack_64_scalar(const int8_t* __restrict src,
                                  uint64_t& p_out, uint64_t& n_out) noexcept {
    uint64_t p = 0, n = 0;
    for (int b = 0; b < 64; ++b) {
        if (src[b] == 1) p |= (1ULL << b);
        else if (src[b] == -1) n |= (1ULL << b);
    }
    p_out = p;
    n_out = n;
}

static inline void pack_64_simd(const int8_t* __restrict src,
                                uint64_t& p_out, uint64_t& n_out) noexcept {
#if DR_ARCH_ARM64
    alignas(16) static constexpr uint8_t kBitMaskBytes[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80
    };
    const uint8x16_t kBitMask = vld1q_u8(kBitMaskBytes);
    const int8x16_t v_pos1 = vdupq_n_s8(1);
    const int8x16_t v_neg1 = vdupq_n_s8(-1);

    uint64_t p = 0;
    uint64_t n = 0;
    for (int chunk = 0; chunk < 4; ++chunk) {
        const int8x16_t v = vld1q_s8(src + chunk * 16);
        const uint8x16_t mp = vandq_u8(vceqq_s8(v, v_pos1), kBitMask);
        const uint8x16_t mn = vandq_u8(vceqq_s8(v, v_neg1), kBitMask);

        const uint16_t p16 = static_cast<uint16_t>(vaddv_u8(vget_low_u8(mp))) |
                             (static_cast<uint16_t>(vaddv_u8(vget_high_u8(mp))) << 8);
        const uint16_t n16 = static_cast<uint16_t>(vaddv_u8(vget_low_u8(mn))) |
                             (static_cast<uint16_t>(vaddv_u8(vget_high_u8(mn))) << 8);

        p |= (static_cast<uint64_t>(p16) << (chunk * 16));
        n |= (static_cast<uint64_t>(n16) << (chunk * 16));
    }
    p_out = p;
    n_out = n;
#elif DR_HAVE_AVX2
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 0));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
    const __m256i vp1 = _mm256_set1_epi8(1);
    const __m256i vn1 = _mm256_set1_epi8(-1);

    const uint32_t p_lo = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, vp1)));
    const uint32_t p_hi = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, vp1)));
    const uint32_t n_lo = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, vn1)));
    const uint32_t n_hi = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, vn1)));

    p_out = static_cast<uint64_t>(p_lo) | (static_cast<uint64_t>(p_hi) << 32);
    n_out = static_cast<uint64_t>(n_lo) | (static_cast<uint64_t>(n_hi) << 32);
#else
    pack_64_scalar(src, p_out, n_out);
#endif
}

static void pack_matrix_simd(const int8_t* __restrict src,
                             DualRailMatrix& dst,
                             size_t rows, size_t K) noexcept {
    const size_t words = K / 64;
    for (size_t r = 0; r < rows; ++r) {
        const int8_t* row_src = &src[r * K];
        uint64_t* dstP = dst.rowP(r);
        uint64_t* dstN = dst.rowN(r);
        for (size_t w = 0; w < words; ++w) {
            pack_64_simd(row_src + w * 64, dstP[w], dstN[w]);
        }
    }
}

static void pack_matrix_scalar(const int8_t* __restrict src,
                               DualRailMatrix& dst,
                               size_t rows, size_t K) noexcept {
    const size_t words = K / 64;
    for (size_t r = 0; r < rows; ++r) {
        const int8_t* row_src = &src[r * K];
        uint64_t* dstP = dst.rowP(r);
        uint64_t* dstN = dst.rowN(r);
        for (size_t w = 0; w < words; ++w) {
            pack_64_scalar(row_src + w * 64, dstP[w], dstN[w]);
        }
    }
}

#if DR_HAVE_AVX512_POPCNT
static void pack_matrix_avx512(const int8_t* __restrict src,
                               DualRailMatrix& dst,
                               size_t rows, size_t K) noexcept {
    const size_t words = K / 64;
    const __m512i vp1 = _mm512_set1_epi8(1);
    const __m512i vn1 = _mm512_set1_epi8(-1);
    for (size_t r = 0; r < rows; ++r) {
        const int8_t* row_src = &src[r * K];
        uint64_t* dstP = dst.rowP(r);
        uint64_t* dstN = dst.rowN(r);
        for (size_t w = 0; w < words; ++w) {
            const __m512i v = _mm512_loadu_si512(row_src + w * 64);
            dstP[w] = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(v, vp1));
            dstN[w] = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(v, vn1));
        }
    }
}
#endif

// ==============================================================================
// 2. Shared SIMD Math Helpers
// ==============================================================================

#if !DR_HAVE_AVX2
static inline void csa3(uint64_t a, uint64_t b, uint64_t c,
                        uint64_t& ones, uint64_t& twos) noexcept {
    const uint64_t u = a ^ b;
    ones = u ^ c;
    twos = (a & b) | (u & c);
}
#endif

#if DR_HAVE_AVX2
static inline __m256i avx2_nibble_lookup() noexcept {
    return _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
}

static inline __m256i avx2_popcnt_epi64(__m256i v, __m256i lut, __m256i mask0f, __m256i zero) noexcept {
    const __m256i lo = _mm256_and_si256(v, mask0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0f);
    const __m256i byte_cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo),
                                             _mm256_shuffle_epi8(lut, hi));
    return _mm256_sad_epu8(byte_cnt, zero);
}

static inline int64_t avx2_hsum_epi64(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi64(lo, hi);
    const __m128i sh = _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2));
    s = _mm_add_epi64(s, sh);
    return static_cast<int64_t>(_mm_cvtsi128_si64(s));
}

static inline int32_t avx2_hsum_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline void avx2_csa3(__m256i a, __m256i b, __m256i c,
                             __m256i& ones, __m256i& twos) noexcept {
    const __m256i u = _mm256_xor_si256(a, b);
    ones = _mm256_xor_si256(u, c);
    twos = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
}
#endif

// ==============================================================================
// 3. Kernels (1x1 Symmetric Loop Structure)
// ==============================================================================

static void gemm_int8_1x1(const int8_t* __restrict A,
                          const int8_t* __restrict BT,
                          int32_t* __restrict C,
                          size_t M, size_t K, size_t N) noexcept {
    for (size_t i = 0; i < M; ++i) {
        const int8_t* a_ptr = &A[i * K];
        for (size_t j = 0; j < N; ++j) {
            const int8_t* b_ptr = &BT[j * K];
            size_t k = 0;
#if DR_ARCH_ARM64
            int32x4_t v0 = vdupq_n_s32(0);
            int32x4_t v1 = vdupq_n_s32(0);
#  if defined(__ARM_FEATURE_DOTPROD)
            for (; k + 32 <= K; k += 32) {
                v0 = vdotq_s32(v0, vld1q_s8(a_ptr + k), vld1q_s8(b_ptr + k));
                v1 = vdotq_s32(v1, vld1q_s8(a_ptr + k + 16), vld1q_s8(b_ptr + k + 16));
            }
#  endif
            for (; k + 16 <= K; k += 16) {
                const int8x16_t va = vld1q_s8(a_ptr + k);
                const int8x16_t vb = vld1q_s8(b_ptr + k);
                v0 = vpadalq_s16(v0, vmull_s8(vget_low_s8(va), vget_low_s8(vb)));
                v1 = vpadalq_s16(v1, vmull_s8(vget_high_s8(va), vget_high_s8(vb)));
            }
            int32_t sum = vaddvq_s32(vaddq_s32(v0, v1));
#elif DR_HAVE_AVX2
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            const __m256i ones16 = _mm256_set1_epi16(1);
            for (; k + 64 <= K; k += 64) {
                const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_ptr + k));
                const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_ptr + k));
                const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_ptr + k + 32));
                const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_ptr + k + 32));

                const __m256i p0 = _mm256_maddubs_epi16(_mm256_sign_epi8(va0, va0),
                                                         _mm256_sign_epi8(vb0, va0));
                const __m256i p1 = _mm256_maddubs_epi16(_mm256_sign_epi8(va1, va1),
                                                         _mm256_sign_epi8(vb1, va1));

                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones16));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones16));
            }
            for (; k + 32 <= K; k += 32) {
                const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_ptr + k));
                const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_ptr + k));
                const __m256i p = _mm256_maddubs_epi16(_mm256_sign_epi8(va, va),
                                                        _mm256_sign_epi8(vb, va));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p, ones16));
            }
            int32_t sum = avx2_hsum_epi32(_mm256_add_epi32(acc0, acc1));
#else
            int32_t sum = 0;
#endif
            for (; k < K; ++k) sum += static_cast<int32_t>(a_ptr[k]) * b_ptr[k];
            C[i * N + j] = sum;
        }
    }
}

static void gemm_dual_rail_popcnt_1x1(const DualRailMatrix& A,
                                      const DualRailMatrix& BT,
                                      int64_t* __restrict C,
                                      size_t M, size_t N) noexcept {
    const size_t words = A.words_per_row;
#if DR_HAVE_AVX2
    const __m256i lut = avx2_nibble_lookup();
    const __m256i mask0f = _mm256_set1_epi8(0x0f);
    const __m256i zero = _mm256_setzero_si256();
#endif
    for (size_t i = 0; i < M; ++i) {
        const uint64_t* aP = A.rowP(i);
        const uint64_t* aN = A.rowN(i);
        for (size_t j = 0; j < N; ++j) {
            const uint64_t* bP = BT.rowP(j);
            const uint64_t* bN = BT.rowN(j);
            int64_t sum = 0;
            size_t w = 0;
#if DR_HAVE_AVX2
            __m256i vacc = _mm256_setzero_si256();
            for (; w + 4 <= words; w += 4) {
                const __m256i vaP = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aP + w));
                const __m256i vaN = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aN + w));
                const __m256i vbP = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bP + w));
                const __m256i vbN = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bN + w));

                const __m256i pos = _mm256_or_si256(_mm256_and_si256(vaP, vbP),
                                                    _mm256_and_si256(vaN, vbN));
                const __m256i neg = _mm256_or_si256(_mm256_and_si256(vaP, vbN),
                                                    _mm256_and_si256(vaN, vbP));
                const __m256i diff = _mm256_sub_epi64(
                    avx2_popcnt_epi64(pos, lut, mask0f, zero),
                    avx2_popcnt_epi64(neg, lut, mask0f, zero));
                vacc = _mm256_add_epi64(vacc, diff);
            }
            sum += avx2_hsum_epi64(vacc);
#endif
            for (; w < words; ++w) {
                sum += dual_rail_word_dot(aP[w], aN[w], bP[w], bN[w]);
            }
            C[i * N + j] = sum;
        }
    }
}

static void gemm_dual_rail_harley_seal_1x1(const DualRailMatrix& A,
                                           const DualRailMatrix& BT,
                                           int64_t* __restrict C,
                                           size_t M, size_t N) noexcept {
    const size_t words = A.words_per_row;
#if DR_HAVE_AVX2
    const __m256i lut = avx2_nibble_lookup();
    const __m256i mask0f = _mm256_set1_epi8(0x0f);
    const __m256i zero = _mm256_setzero_si256();
#endif
    for (size_t i = 0; i < M; ++i) {
        const uint64_t* aP = A.rowP(i);
        const uint64_t* aN = A.rowN(i);
        for (size_t j = 0; j < N; ++j) {
            const uint64_t* bP = BT.rowP(j);
            const uint64_t* bN = BT.rowN(j);
            int64_t sum = 0;
            size_t w = 0;
#if DR_HAVE_AVX2
            __m256i vacc = _mm256_setzero_si256();
            for (; w + 12 <= words; w += 12) {
                auto load_pn = [&](size_t off, __m256i& pos, __m256i& neg) {
                    const __m256i vaP = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aP + w + off));
                    const __m256i vaN = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aN + w + off));
                    const __m256i vbP = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bP + w + off));
                    const __m256i vbN = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bN + w + off));
                    pos = _mm256_or_si256(_mm256_and_si256(vaP, vbP), _mm256_and_si256(vaN, vbN));
                    neg = _mm256_or_si256(_mm256_and_si256(vaP, vbN), _mm256_and_si256(vaN, vbP));
                };
                __m256i p0, p1, p2, n0, n1, n2;
                load_pn(0, p0, n0);
                load_pn(4, p1, n1);
                load_pn(8, p2, n2);

                __m256i p_ones, p_twos, n_ones, n_twos;
                avx2_csa3(p0, p1, p2, p_ones, p_twos);
                avx2_csa3(n0, n1, n2, n_ones, n_twos);

                const __m256i c_p1 = avx2_popcnt_epi64(p_ones, lut, mask0f, zero);
                const __m256i c_p2 = avx2_popcnt_epi64(p_twos, lut, mask0f, zero);
                const __m256i c_n1 = avx2_popcnt_epi64(n_ones, lut, mask0f, zero);
                const __m256i c_n2 = avx2_popcnt_epi64(n_twos, lut, mask0f, zero);

                const __m256i pos_sum = _mm256_add_epi64(c_p1, _mm256_slli_epi64(c_p2, 1));
                const __m256i neg_sum = _mm256_add_epi64(c_n1, _mm256_slli_epi64(c_n2, 1));
                vacc = _mm256_add_epi64(vacc, _mm256_sub_epi64(pos_sum, neg_sum));
            }
            for (; w + 4 <= words; w += 4) {
                const __m256i vaP = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aP + w));
                const __m256i vaN = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aN + w));
                const __m256i vbP = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bP + w));
                const __m256i vbN = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bN + w));
                const __m256i pos = _mm256_or_si256(_mm256_and_si256(vaP, vbP),
                                                    _mm256_and_si256(vaN, vbN));
                const __m256i neg = _mm256_or_si256(_mm256_and_si256(vaP, vbN),
                                                    _mm256_and_si256(vaN, vbP));
                vacc = _mm256_add_epi64(vacc, _mm256_sub_epi64(
                    avx2_popcnt_epi64(pos, lut, mask0f, zero),
                    avx2_popcnt_epi64(neg, lut, mask0f, zero)));
            }
            sum += avx2_hsum_epi64(vacc);
#else
            for (; w + 3 <= words; w += 3) {
                const uint64_t p0 = (aP[w] & bP[w]) | (aN[w] & bN[w]);
                const uint64_t p1 = (aP[w + 1] & bP[w + 1]) | (aN[w + 1] & bN[w + 1]);
                const uint64_t p2 = (aP[w + 2] & bP[w + 2]) | (aN[w + 2] & bN[w + 2]);

                const uint64_t n0 = (aP[w] & bN[w]) | (aN[w] & bP[w]);
                const uint64_t n1 = (aP[w + 1] & bN[w + 1]) | (aN[w + 1] & bP[w + 1]);
                const uint64_t n2 = (aP[w + 2] & bN[w + 2]) | (aN[w + 2] & bP[w + 2]);

                uint64_t p_ones, p_twos, n_ones, n_twos;
                csa3(p0, p1, p2, p_ones, p_twos);
                csa3(n0, n1, n2, n_ones, n_twos);

                sum += static_cast<int64_t>(popcnt64(p_ones)) +
                       2LL * static_cast<int64_t>(popcnt64(p_twos)) -
                       static_cast<int64_t>(popcnt64(n_ones)) -
                       2LL * static_cast<int64_t>(popcnt64(n_twos));
            }
#endif
            for (; w < words; ++w) {
                sum += dual_rail_word_dot(aP[w], aN[w], bP[w], bN[w]);
            }
            C[i * N + j] = sum;
        }
    }
}

#if DR_ARCH_ARM64
static void gemm_dual_rail_neon128_1x1(const DualRailMatrix& A,
                                       const DualRailMatrix& BT,
                                       int64_t* __restrict C,
                                       size_t M, size_t N) noexcept {
    const size_t words = A.words_per_row;
    for (size_t i = 0; i < M; ++i) {
        const uint64_t* aP = A.rowP(i);
        const uint64_t* aN = A.rowN(i);
        for (size_t j = 0; j < N; ++j) {
            const uint64_t* bP = BT.rowP(j);
            const uint64_t* bN = BT.rowN(j);
            uint16x8_t acc_p = vdupq_n_u16(0);
            uint16x8_t acc_n = vdupq_n_u16(0);
            size_t w = 0;
            for (; w + 2 <= words; w += 2) {
                const uint64x2_t ap = vld1q_u64(aP + w);
                const uint64x2_t an = vld1q_u64(aN + w);
                const uint64x2_t bp = vld1q_u64(bP + w);
                const uint64x2_t bn = vld1q_u64(bN + w);
                const uint8x16_t pp = vreinterpretq_u8_u64(vorrq_u64(vandq_u64(ap, bp), vandq_u64(an, bn)));
                const uint8x16_t np = vreinterpretq_u8_u64(vorrq_u64(vandq_u64(ap, bn), vandq_u64(an, bp)));
                acc_p = vpadalq_u8(acc_p, vcntq_u8(pp));
                acc_n = vpadalq_u8(acc_n, vcntq_u8(np));
            }
            int64_t sum = static_cast<int64_t>(vaddvq_u32(vpaddlq_u16(acc_p))) -
                          static_cast<int64_t>(vaddvq_u32(vpaddlq_u16(acc_n)));
            for (; w < words; ++w) {
                sum += dual_rail_word_dot(aP[w], aN[w], bP[w], bN[w]);
            }
            C[i * N + j] = sum;
        }
    }
}
#endif

// ==============================================================================
// 4. Register-Tiled Microkernels
//    ARM64 NEON:  4x4 tile (32 vector registers -> zero register spills)
//    x86_64 AVX2: 2x4 tile (16 YMM registers    -> zero register spills)
// ==============================================================================

static void gemm_int8_tiled(const int8_t* __restrict A,
                            const int8_t* __restrict BT,
                            int32_t* __restrict C,
                            size_t M, size_t K, size_t N) noexcept {
#if DR_ARCH_ARM64 && defined(__ARM_FEATURE_DOTPROD)
    size_t i = 0;
    for (; i + 4 <= M; i += 4) {
        const int8_t* a0 = &A[(i + 0) * K];
        const int8_t* a1 = &A[(i + 1) * K];
        const int8_t* a2 = &A[(i + 2) * K];
        const int8_t* a3 = &A[(i + 3) * K];

        size_t j = 0;
        for (; j + 4 <= N; j += 4) {
            const int8_t* b0 = &BT[(j + 0) * K];
            const int8_t* b1 = &BT[(j + 1) * K];
            const int8_t* b2 = &BT[(j + 2) * K];
            const int8_t* b3 = &BT[(j + 3) * K];

            int32x4_t acc[4][4];
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = vdupq_n_s32(0);

            size_t k = 0;
            for (; k + 16 <= K; k += 16) {
                const int8x16_t va0 = vld1q_s8(a0 + k);
                const int8x16_t va1 = vld1q_s8(a1 + k);
                const int8x16_t va2 = vld1q_s8(a2 + k);
                const int8x16_t va3 = vld1q_s8(a3 + k);

                const int8x16_t vb0 = vld1q_s8(b0 + k);
                acc[0][0] = vdotq_s32(acc[0][0], va0, vb0);
                acc[1][0] = vdotq_s32(acc[1][0], va1, vb0);
                acc[2][0] = vdotq_s32(acc[2][0], va2, vb0);
                acc[3][0] = vdotq_s32(acc[3][0], va3, vb0);

                const int8x16_t vb1 = vld1q_s8(b1 + k);
                acc[0][1] = vdotq_s32(acc[0][1], va0, vb1);
                acc[1][1] = vdotq_s32(acc[1][1], va1, vb1);
                acc[2][1] = vdotq_s32(acc[2][1], va2, vb1);
                acc[3][1] = vdotq_s32(acc[3][1], va3, vb1);

                const int8x16_t vb2 = vld1q_s8(b2 + k);
                acc[0][2] = vdotq_s32(acc[0][2], va0, vb2);
                acc[1][2] = vdotq_s32(acc[1][2], va1, vb2);
                acc[2][2] = vdotq_s32(acc[2][2], va2, vb2);
                acc[3][2] = vdotq_s32(acc[3][2], va3, vb2);

                const int8x16_t vb3 = vld1q_s8(b3 + k);
                acc[0][3] = vdotq_s32(acc[0][3], va0, vb3);
                acc[1][3] = vdotq_s32(acc[1][3], va1, vb3);
                acc[2][3] = vdotq_s32(acc[2][3], va2, vb3);
                acc[3][3] = vdotq_s32(acc[3][3], va3, vb3);
            }

            int32_t tail[4][4] = {};
            for (; k < K; ++k) {
                const int32_t ta[4] = {a0[k], a1[k], a2[k], a3[k]};
                const int32_t tb[4] = {b0[k], b1[k], b2[k], b3[k]};
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        tail[r][c] += ta[r] * tb[c];
            }
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    C[(i + r) * N + (j + c)] = vaddvq_s32(acc[r][c]) + tail[r][c];
        }
        for (; j < N; ++j)
            for (int r = 0; r < 4; ++r)
                gemm_int8_1x1(&A[(i + r) * K], &BT[j * K], &C[(i + r) * N + j], 1, K, 1);
    }
    if (i < M) gemm_int8_1x1(&A[i * K], BT, &C[i * N], M - i, K, N);

#elif DR_HAVE_AVX2
    const __m256i ones16 = _mm256_set1_epi16(1);
    size_t i = 0;
    for (; i + 2 <= M; i += 2) {
        const int8_t* a0 = &A[(i + 0) * K];
        const int8_t* a1 = &A[(i + 1) * K];

        size_t j = 0;
        for (; j + 4 <= N; j += 4) {
            const int8_t* b0 = &BT[(j + 0) * K];
            const int8_t* b1 = &BT[(j + 1) * K];
            const int8_t* b2 = &BT[(j + 2) * K];
            const int8_t* b3 = &BT[(j + 3) * K];

            __m256i acc[2][4];
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = _mm256_setzero_si256();

            size_t k = 0;
            for (; k + 32 <= K; k += 32) {
                const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + k));
                const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1 + k));
                const __m256i abs0 = _mm256_sign_epi8(va0, va0);
                const __m256i abs1 = _mm256_sign_epi8(va1, va1);

                const int8_t* bptrs[4] = {b0, b1, b2, b3};
                for (int c = 0; c < 4; ++c) {
                    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bptrs[c] + k));
                    const __m256i p0 = _mm256_maddubs_epi16(abs0, _mm256_sign_epi8(vb, va0));
                    const __m256i p1 = _mm256_maddubs_epi16(abs1, _mm256_sign_epi8(vb, va1));
                    acc[0][c] = _mm256_add_epi32(acc[0][c], _mm256_madd_epi16(p0, ones16));
                    acc[1][c] = _mm256_add_epi32(acc[1][c], _mm256_madd_epi16(p1, ones16));
                }
            }

            int32_t tail[2][4] = {};
            for (; k < K; ++k) {
                const int32_t ta[2] = {a0[k], a1[k]};
                const int32_t tb[4] = {b0[k], b1[k], b2[k], b3[k]};
                for (int r = 0; r < 2; ++r)
                    for (int c = 0; c < 4; ++c)
                        tail[r][c] += ta[r] * tb[c];
            }
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 4; ++c)
                    C[(i + r) * N + (j + c)] = avx2_hsum_epi32(acc[r][c]) + tail[r][c];
        }
        for (; j < N; ++j)
            for (int r = 0; r < 2; ++r)
                gemm_int8_1x1(&A[(i + r) * K], &BT[j * K], &C[(i + r) * N + j], 1, K, 1);
    }
    if (i < M) gemm_int8_1x1(&A[i * K], BT, &C[i * N], M - i, K, N);
#else
    gemm_int8_1x1(A, BT, C, M, K, N);
#endif
}

static void gemm_dual_rail_popcnt_tiled(const DualRailMatrix& A,
                                        const DualRailMatrix& BT,
                                        int64_t* __restrict C,
                                        size_t M, size_t N) noexcept {
#if DR_ARCH_ARM64
    const size_t words = A.words_per_row;
    size_t i = 0;
    for (; i + 4 <= M; i += 4) {
        const uint64_t* aP[4] = {A.rowP(i), A.rowP(i + 1), A.rowP(i + 2), A.rowP(i + 3)};
        const uint64_t* aN[4] = {A.rowN(i), A.rowN(i + 1), A.rowN(i + 2), A.rowN(i + 3)};

        size_t j = 0;
        for (; j + 4 <= N; j += 4) {
            const uint64_t* bP[4] = {BT.rowP(j), BT.rowP(j + 1), BT.rowP(j + 2), BT.rowP(j + 3)};
            const uint64_t* bN[4] = {BT.rowN(j), BT.rowN(j + 1), BT.rowN(j + 2), BT.rowN(j + 3)};

            int64_t acc_total[4][4] = {};
            size_t w = 0;
            // Batch up to 8 W=2 steps (16 words = 1024 trits; max |byte| = 64 <= 127)
            while (w + 2 <= words) {
                const size_t w_lim = std::min(words, w + 16);
                int8x16_t acc8[4][4];
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        acc8[r][c] = vdupq_n_s8(0);

                for (; w + 2 <= w_lim; w += 2) {
                    const uint64x2_t vaP0 = vld1q_u64(aP[0] + w), vaN0 = vld1q_u64(aN[0] + w);
                    const uint64x2_t vaP1 = vld1q_u64(aP[1] + w), vaN1 = vld1q_u64(aN[1] + w);
                    const uint64x2_t vaP2 = vld1q_u64(aP[2] + w), vaN2 = vld1q_u64(aN[2] + w);
                    const uint64x2_t vaP3 = vld1q_u64(aP[3] + w), vaN3 = vld1q_u64(aN[3] + w);

                    for (int c = 0; c < 4; ++c) {
                        const uint64x2_t vbP = vld1q_u64(bP[c] + w);
                        const uint64x2_t vbN = vld1q_u64(bN[c] + w);

                        auto accum_cell = [&](int r, uint64x2_t vp, uint64x2_t vn) {
                            const uint64x2_t pos = vorrq_u64(vandq_u64(vp, vbP), vandq_u64(vn, vbN));
                            const uint64x2_t neg = vorrq_u64(vandq_u64(vp, vbN), vandq_u64(vn, vbP));
                            const uint8x16_t cp = vcntq_u8(vreinterpretq_u8_u64(pos));
                            const uint8x16_t cn = vcntq_u8(vreinterpretq_u8_u64(neg));
                            acc8[r][c] = vaddq_s8(
                                acc8[r][c],
                                vsubq_s8(vreinterpretq_s8_u8(cp), vreinterpretq_s8_u8(cn)));
                        };
                        accum_cell(0, vaP0, vaN0);
                        accum_cell(1, vaP1, vaN1);
                        accum_cell(2, vaP2, vaN2);
                        accum_cell(3, vaP3, vaN3);
                    }
                }
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        acc_total[r][c] += vaddvq_s32(vpaddlq_s16(vpaddlq_s8(acc8[r][c])));
            }

            for (; w < words; ++w) {
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        acc_total[r][c] += dual_rail_word_dot(aP[r][w], aN[r][w], bP[c][w], bN[c][w]);
                    }
                }
            }
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    C[(i + r) * N + (j + c)] = acc_total[r][c];
        }
        for (; j < N; ++j) {
            for (int r = 0; r < 4; ++r) {
                C[(i + r) * N + j] = dual_rail_row_dot(aP[r], aN[r], BT.rowP(j), BT.rowN(j), words);
            }
        }
    }
    for (; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            C[i * N + j] = dual_rail_row_dot(A.rowP(i), A.rowN(i), BT.rowP(j), BT.rowN(j), words);
        }
    }

#elif DR_HAVE_AVX2
    const size_t words = A.words_per_row;
    const __m256i lut = avx2_nibble_lookup();
    const __m256i mask0f = _mm256_set1_epi8(0x0f);
    const __m256i zero = _mm256_setzero_si256();

    size_t i = 0;
    for (; i + 2 <= M; i += 2) {
        const uint64_t* aP0 = A.rowP(i + 0), * aN0 = A.rowN(i + 0);
        const uint64_t* aP1 = A.rowP(i + 1), * aN1 = A.rowN(i + 1);

        size_t j = 0;
        for (; j + 4 <= N; j += 4) {
            const uint64_t* bP[4] = {BT.rowP(j), BT.rowP(j + 1), BT.rowP(j + 2), BT.rowP(j + 3)};
            const uint64_t* bN[4] = {BT.rowN(j), BT.rowN(j + 1), BT.rowN(j + 2), BT.rowN(j + 3)};

            __m256i acc[2][4];
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = _mm256_setzero_si256();

            size_t w = 0;
            for (; w + 4 <= words; w += 4) {
                const __m256i vaP0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aP0 + w));
                const __m256i vaN0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aN0 + w));
                const __m256i vaP1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aP1 + w));
                const __m256i vaN1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aN1 + w));

                for (int c = 0; c < 4; ++c) {
                    const __m256i vbP = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bP[c] + w));
                    const __m256i vbN = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bN[c] + w));

                    auto accum = [&](int r, __m256i vp, __m256i vn) {
                        const __m256i pos = _mm256_or_si256(_mm256_and_si256(vp, vbP),
                                                            _mm256_and_si256(vn, vbN));
                        const __m256i neg = _mm256_or_si256(_mm256_and_si256(vp, vbN),
                                                            _mm256_and_si256(vn, vbP));
                        acc[r][c] = _mm256_add_epi64(acc[r][c], _mm256_sub_epi64(
                            avx2_popcnt_epi64(pos, lut, mask0f, zero),
                            avx2_popcnt_epi64(neg, lut, mask0f, zero)));
                    };
                    accum(0, vaP0, vaN0);
                    accum(1, vaP1, vaN1);
                }
            }

            int64_t tail[2][4] = {};
            for (; w < words; ++w) {
                const uint64_t ap0 = aP0[w], an0 = aN0[w], ap1 = aP1[w], an1 = aN1[w];
                for (int c = 0; c < 4; ++c) {
                    const uint64_t bp = bP[c][w], bn = bN[c][w];
                    tail[0][c] += dual_rail_word_dot(ap0, an0, bp, bn);
                    tail[1][c] += dual_rail_word_dot(ap1, an1, bp, bn);
                }
            }
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 4; ++c)
                    C[(i + r) * N + (j + c)] = avx2_hsum_epi64(acc[r][c]) + tail[r][c];
        }
        for (; j < N; ++j) {
            C[(i + 0) * N + j] = dual_rail_row_dot(aP0, aN0, BT.rowP(j), BT.rowN(j), words);
            C[(i + 1) * N + j] = dual_rail_row_dot(aP1, aN1, BT.rowP(j), BT.rowN(j), words);
        }
    }
    for (; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            C[i * N + j] = dual_rail_row_dot(A.rowP(i), A.rowN(i), BT.rowP(j), BT.rowN(j), words);
        }
    }
#else
    gemm_dual_rail_popcnt_1x1(A, BT, C, M, N);
#endif
}

// ==============================================================================
// 5. Optional AVX-512 Suite (VPOPCNTDQ + VPTERNLOGQ vs AVX512-VNNI / BW)
// ==============================================================================

#if DR_HAVE_AVX512_POPCNT
static inline int64_t avx512_hsum_epi64(__m512i v) noexcept {
    const __m256i lo = _mm512_castsi512_si256(v);
    const __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    return avx2_hsum_epi64(_mm256_add_epi64(lo, hi));
}

static inline int32_t avx512_hsum_epi32(__m512i v) noexcept {
    const __m256i lo = _mm512_castsi512_si256(v);
    const __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    return avx2_hsum_epi32(_mm256_add_epi32(lo, hi));
}

static inline __m512i avx512_int8_acc(__m512i acc, __m512i abs_a,
                                      __mmask64 neg_mask, __m512i vb,
                                      __m512i zero, __m512i ones16) noexcept {
    const __m512i sb = _mm512_mask_sub_epi8(vb, neg_mask, zero, vb);
#if DR_HAVE_AVX512_VNNI
    (void)ones16;
    return _mm512_dpbusd_epi32(acc, abs_a, sb);
#else
    return _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(abs_a, sb), ones16));
#endif
}

static inline __m512i avx512_dual_rail_step(__m512i aP, __m512i aN,
                                            __m512i bP, __m512i bN) noexcept {
    // imm8 = 0xF8 computes (src1 | (src2 & src3)), merging AND + OR into one vpternlogq.
    const __m512i pos = _mm512_ternarylogic_epi64(_mm512_and_si512(aP, bP), aN, bN, 0xF8);
    const __m512i neg = _mm512_ternarylogic_epi64(_mm512_and_si512(aP, bN), aN, bP, 0xF8);
    return _mm512_sub_epi64(_mm512_popcnt_epi64(pos), _mm512_popcnt_epi64(neg));
}

static void gemm_int8_avx512_1x1(const int8_t* __restrict A,
                                 const int8_t* __restrict BT,
                                 int32_t* __restrict C,
                                 size_t M, size_t K, size_t N) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones16 = _mm512_set1_epi16(1);
    for (size_t i = 0; i < M; ++i) {
        const int8_t* a_ptr = &A[i * K];
        for (size_t j = 0; j < N; ++j) {
            const int8_t* b_ptr = &BT[j * K];
            __m512i acc = _mm512_setzero_si512();
            size_t k = 0;
            for (; k + 64 <= K; k += 64) {
                const __m512i va = _mm512_loadu_si512(a_ptr + k);
                const __m512i vb = _mm512_loadu_si512(b_ptr + k);
                acc = avx512_int8_acc(acc, _mm512_abs_epi8(va),
                                      _mm512_movepi8_mask(va), vb, zero, ones16);
            }
            int32_t sum = avx512_hsum_epi32(acc);
            for (; k < K; ++k) sum += static_cast<int32_t>(a_ptr[k]) * b_ptr[k];
            C[i * N + j] = sum;
        }
    }
}

static void gemm_dual_rail_avx512_1x1(const DualRailMatrix& A,
                                      const DualRailMatrix& BT,
                                      int64_t* __restrict C,
                                      size_t M, size_t N) noexcept {
    const size_t words = A.words_per_row;
    for (size_t i = 0; i < M; ++i) {
        const uint64_t* aP = A.rowP(i);
        const uint64_t* aN = A.rowN(i);
        for (size_t j = 0; j < N; ++j) {
            const uint64_t* bP = BT.rowP(j);
            const uint64_t* bN = BT.rowN(j);
            __m512i acc = _mm512_setzero_si512();
            size_t w = 0;
            for (; w + 8 <= words; w += 8) {
                const __m512i vaP = _mm512_loadu_si512(aP + w);
                const __m512i vaN = _mm512_loadu_si512(aN + w);
                const __m512i vbP = _mm512_loadu_si512(bP + w);
                const __m512i vbN = _mm512_loadu_si512(bN + w);
                acc = _mm512_add_epi64(acc, avx512_dual_rail_step(vaP, vaN, vbP, vbN));
            }
            int64_t sum = avx512_hsum_epi64(acc);
            for (; w < words; ++w) sum += dual_rail_word_dot(aP[w], aN[w], bP[w], bN[w]);
            C[i * N + j] = sum;
        }
    }
}

static void gemm_int8_avx512_tiled(const int8_t* __restrict A,
                                   const int8_t* __restrict BT,
                                   int32_t* __restrict C,
                                   size_t M, size_t K, size_t N) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones16 = _mm512_set1_epi16(1);
    size_t i = 0;
    for (; i + 4 <= M; i += 4) {
        const int8_t* a_rows[4] = {
            &A[(i + 0) * K], &A[(i + 1) * K], &A[(i + 2) * K], &A[(i + 3) * K]
        };
        size_t j = 0;
        for (; j + 4 <= N; j += 4) {
            const int8_t* b_cols[4] = {
                &BT[(j + 0) * K], &BT[(j + 1) * K], &BT[(j + 2) * K], &BT[(j + 3) * K]
            };
            __m512i acc[4][4];
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = _mm512_setzero_si512();

            size_t k = 0;
            for (; k + 64 <= K; k += 64) {
                __m512i abs_a[4];
                __mmask64 neg_a[4];
                for (int r = 0; r < 4; ++r) {
                    const __m512i va = _mm512_loadu_si512(a_rows[r] + k);
                    abs_a[r] = _mm512_abs_epi8(va);
                    neg_a[r] = _mm512_movepi8_mask(va);
                }
                for (int c = 0; c < 4; ++c) {
                    const __m512i vb = _mm512_loadu_si512(b_cols[c] + k);
                    for (int r = 0; r < 4; ++r) {
                        acc[r][c] = avx512_int8_acc(acc[r][c], abs_a[r], neg_a[r], vb, zero, ones16);
                    }
                }
            }

            int32_t tail[4][4] = {};
            for (; k < K; ++k) {
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        tail[r][c] += static_cast<int32_t>(a_rows[r][k]) * b_cols[c][k];
            }
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    C[(i + r) * N + (j + c)] = avx512_hsum_epi32(acc[r][c]) + tail[r][c];
        }
        for (; j < N; ++j)
            for (int r = 0; r < 4; ++r)
                gemm_int8_avx512_1x1(a_rows[r], &BT[j * K], &C[(i + r) * N + j], 1, K, 1);
    }
    if (i < M) gemm_int8_avx512_1x1(&A[i * K], BT, &C[i * N], M - i, K, N);
}

static void gemm_dual_rail_avx512_tiled(const DualRailMatrix& A,
                                        const DualRailMatrix& BT,
                                        int64_t* __restrict C,
                                        size_t M, size_t N) noexcept {
    const size_t words = A.words_per_row;
    size_t i = 0;
    for (; i + 4 <= M; i += 4) {
        const uint64_t* aP[4] = {A.rowP(i), A.rowP(i + 1), A.rowP(i + 2), A.rowP(i + 3)};
        const uint64_t* aN[4] = {A.rowN(i), A.rowN(i + 1), A.rowN(i + 2), A.rowN(i + 3)};
        size_t j = 0;
        for (; j + 4 <= N; j += 4) {
            const uint64_t* bP[4] = {BT.rowP(j), BT.rowP(j + 1), BT.rowP(j + 2), BT.rowP(j + 3)};
            const uint64_t* bN[4] = {BT.rowN(j), BT.rowN(j + 1), BT.rowN(j + 2), BT.rowN(j + 3)};
            __m512i acc[4][4];
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = _mm512_setzero_si512();

            size_t w = 0;
            for (; w + 8 <= words; w += 8) {
                __m512i vaP[4], vaN[4];
                for (int r = 0; r < 4; ++r) {
                    vaP[r] = _mm512_loadu_si512(aP[r] + w);
                    vaN[r] = _mm512_loadu_si512(aN[r] + w);
                }
                for (int c = 0; c < 4; ++c) {
                    const __m512i vbP = _mm512_loadu_si512(bP[c] + w);
                    const __m512i vbN = _mm512_loadu_si512(bN[c] + w);
                    for (int r = 0; r < 4; ++r) {
                        acc[r][c] = _mm512_add_epi64(
                            acc[r][c], avx512_dual_rail_step(vaP[r], vaN[r], vbP, vbN));
                    }
                }
            }

            int64_t tail[4][4] = {};
            for (; w < words; ++w)
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        tail[r][c] += dual_rail_word_dot(aP[r][w], aN[r][w], bP[c][w], bN[c][w]);

            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    C[(i + r) * N + (j + c)] = avx512_hsum_epi64(acc[r][c]) + tail[r][c];
        }
        for (; j < N; ++j)
            for (int r = 0; r < 4; ++r)
                C[(i + r) * N + j] = dual_rail_row_dot(aP[r], aN[r], BT.rowP(j), BT.rowN(j), words);
    }
    for (; i < M; ++i)
        for (size_t j = 0; j < N; ++j)
            C[i * N + j] = dual_rail_row_dot(A.rowP(i), A.rowN(i), BT.rowP(j), BT.rowN(j), words);
}
#endif

// ==============================================================================
// 6. Timing & Verification Harness
// ==============================================================================

template <typename Fn>
static double bench_median_ms(size_t warmup, size_t iters, Fn&& fn) {
    for (size_t i = 0; i < warmup; ++i) fn();
    std::vector<double> samples;
    samples.reserve(iters);
    for (size_t i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[iters / 2];
}

static void print_environment() {
#if DR_ARCH_ARM64
    const char* arch = "arm64 (Apple Silicon / AArch64)";
#  if defined(__ARM_FEATURE_DOTPROD)
    const char* simd = "NEON + DOTPROD (vdotq_s32 + vcntq_u8)";
#  else
    const char* simd = "NEON (vmull_s8/vpadalq + vcntq_u8, no DOTPROD)";
#  endif
#elif DR_ARCH_X64
    const char* arch = "x86_64";
#  if DR_HAVE_AVX512_POPCNT
#    if DR_HAVE_AVX512_VNNI
    const char* simd = "AVX2 (vpmaddubsw/vpshufb) + AVX-512 (vpdpbusd + vpopcntq + vpternlogq)";
#    else
    const char* simd = "AVX2 (vpmaddubsw/vpshufb) + AVX-512 (bw + vpopcntq + vpternlogq)";
#    endif
#  elif DR_HAVE_AVX2
    const char* simd = "AVX2 (vpmaddubsw + vpshufb + movemask)";
#  else
    const char* simd = "WARNING: Scalar fallback (compile with -march=native / -mavx2 or /arch:AVX2!)";
#  endif
#else
    const char* arch = "unknown";
    const char* simd = "scalar";
#endif

#if defined(_MSC_VER) && !defined(__clang__)
    std::cout << "Compiler : MSVC " << _MSC_FULL_VER << "\n";
#elif defined(__clang__)
    std::cout << "Compiler : Clang " << __clang_major__ << "." << __clang_minor__ << "." << __clang_patchlevel__ << "\n";
#elif defined(__GNUC__)
    std::cout << "Compiler : GCC " << __GNUC__ << "." << __GNUC_MINOR__ << "." << __GNUC_PATCHLEVEL__ << "\n";
#endif
    std::cout << "Arch     : " << arch << "\n"
              << "SIMD     : " << simd << "\n"
              << "Domain   : Balanced Ternary T x T in {-1, 0, +1} (exact int64 oracle)\n\n";
}

static int run_suite(size_t M, size_t K, size_t N, size_t warmup, size_t iters) {
    const double total_ops = 2.0 * static_cast<double>(M) * K * N;

    std::mt19937_64 rng(1337ULL ^ K);
    std::vector<int8_t> A_i8(M * K), BT_i8(N * K);
    for (auto& v : A_i8) v = static_cast<int8_t>((rng() % 3) - 1);
    for (auto& v : BT_i8) v = static_cast<int8_t>((rng() % 3) - 1);

    DualRailMatrix A_dr, BT_dr, A_scalar;
    A_dr.resize(M, K / 64);
    BT_dr.resize(N, K / 64);
    A_scalar.resize(M, K / 64);

    pack_matrix_simd(A_i8.data(), A_dr, M, K);
    pack_matrix_simd(BT_i8.data(), BT_dr, N, K);
    pack_matrix_scalar(A_i8.data(), A_scalar, M, K);

    if (A_dr.P != A_scalar.P || A_dr.N != A_scalar.N) {
        std::cerr << "[FAIL] SIMD packer mismatch vs scalar packer at K=" << K << "\n";
        return 1;
    }

#if DR_HAVE_AVX512_POPCNT
    DualRailMatrix A_dr_512, BT_dr_512;
    A_dr_512.resize(M, K / 64);
    BT_dr_512.resize(N, K / 64);
    pack_matrix_avx512(A_i8.data(), A_dr_512, M, K);
    pack_matrix_avx512(BT_i8.data(), BT_dr_512, N, K);
    if (A_dr_512.P != A_scalar.P || A_dr_512.N != A_scalar.N) {
        std::cerr << "[FAIL] AVX-512 64-bit mask packer mismatch vs scalar packer at K=" << K << "\n";
        return 1;
    }
#endif

    std::vector<int32_t> C_i8_1x1(M * N, 0), C_i8_tiled(M * N, 0);
    std::vector<int64_t> C_pop_1x1(M * N, 0), C_hs_1x1(M * N, 0), C_pop_tiled(M * N, 0);
#if DR_ARCH_ARM64
    std::vector<int64_t> C_neon128_1x1(M * N, 0);
#endif
#if DR_HAVE_AVX512_POPCNT
    std::vector<int32_t> C_i8_512_1x1(M * N, 0), C_i8_512_tiled(M * N, 0);
    std::vector<int64_t> C_pop_512_1x1(M * N, 0), C_pop_512_tiled(M * N, 0);
#endif

    gemm_int8_1x1(A_i8.data(), BT_i8.data(), C_i8_1x1.data(), M, K, N);
    gemm_dual_rail_popcnt_1x1(A_dr, BT_dr, C_pop_1x1.data(), M, N);
#if DR_ARCH_ARM64
    gemm_dual_rail_neon128_1x1(A_dr, BT_dr, C_neon128_1x1.data(), M, N);
#endif
    gemm_dual_rail_harley_seal_1x1(A_dr, BT_dr, C_hs_1x1.data(), M, N);
    gemm_int8_tiled(A_i8.data(), BT_i8.data(), C_i8_tiled.data(), M, K, N);
    gemm_dual_rail_popcnt_tiled(A_dr, BT_dr, C_pop_tiled.data(), M, N);
#if DR_HAVE_AVX512_POPCNT
    gemm_int8_avx512_1x1(A_i8.data(), BT_i8.data(), C_i8_512_1x1.data(), M, K, N);
    gemm_dual_rail_avx512_1x1(A_dr_512, BT_dr_512, C_pop_512_1x1.data(), M, N);
    gemm_int8_avx512_tiled(A_i8.data(), BT_i8.data(), C_i8_512_tiled.data(), M, K, N);
    gemm_dual_rail_avx512_tiled(A_dr_512, BT_dr_512, C_pop_512_tiled.data(), M, N);
#endif

    for (size_t idx = 0; idx < M * N; ++idx) {
        if (C_i8_1x1[idx] != C_pop_1x1[idx] ||
            C_i8_1x1[idx] != C_hs_1x1[idx] ||
            C_i8_1x1[idx] != C_i8_tiled[idx] ||
            C_i8_1x1[idx] != C_pop_tiled[idx]
#if DR_ARCH_ARM64
            || C_i8_1x1[idx] != C_neon128_1x1[idx]
#endif
#if DR_HAVE_AVX512_POPCNT
            || C_i8_1x1[idx] != C_i8_512_1x1[idx]
            || C_i8_1x1[idx] != C_pop_512_1x1[idx]
            || C_i8_1x1[idx] != C_i8_512_tiled[idx]
            || C_i8_1x1[idx] != C_pop_512_tiled[idx]
#endif
        ) {
            std::cerr << "[FAIL] Mismatch at K=" << K << " idx=" << idx
                      << " ref=" << C_i8_1x1[idx]
                      << " pop1x1=" << C_pop_1x1[idx]
                      << " hs1x1=" << C_hs_1x1[idx]
                      << " i8t=" << C_i8_tiled[idx]
                      << " popt=" << C_pop_tiled[idx] << "\n";
            return 1;
        }
    }

    std::cout << "[PASS] Exact Equivalence Verified across all kernels + SIMD packer "
              << "(M=" << M << ", K=" << K << ", N=" << N << ", words=" << (K / 64) << ")\n";

    const double ms_i8_1x1 = bench_median_ms(warmup, iters, [&]() {
        gemm_int8_1x1(A_i8.data(), BT_i8.data(), C_i8_1x1.data(), M, K, N);
        clobberMemory(C_i8_1x1.data());
    });
    const double ms_pop_1x1_k = bench_median_ms(warmup, iters, [&]() {
        gemm_dual_rail_popcnt_1x1(A_dr, BT_dr, C_pop_1x1.data(), M, N);
        clobberMemory(C_pop_1x1.data());
    });
    const double ms_pop_1x1_e2e = bench_median_ms(warmup, iters, [&]() {
        pack_matrix_simd(A_i8.data(), A_dr, M, K);
        gemm_dual_rail_popcnt_1x1(A_dr, BT_dr, C_pop_1x1.data(), M, N);
        clobberMemory(C_pop_1x1.data());
    });
#if DR_ARCH_ARM64
    const double ms_neon128_k = bench_median_ms(warmup, iters, [&]() {
        gemm_dual_rail_neon128_1x1(A_dr, BT_dr, C_neon128_1x1.data(), M, N);
        clobberMemory(C_neon128_1x1.data());
    });
    const double ms_neon128_e2e = bench_median_ms(warmup, iters, [&]() {
        pack_matrix_simd(A_i8.data(), A_dr, M, K);
        gemm_dual_rail_neon128_1x1(A_dr, BT_dr, C_neon128_1x1.data(), M, N);
        clobberMemory(C_neon128_1x1.data());
    });
#endif
    const double ms_hs_1x1_k = bench_median_ms(warmup, iters, [&]() {
        gemm_dual_rail_harley_seal_1x1(A_dr, BT_dr, C_hs_1x1.data(), M, N);
        clobberMemory(C_hs_1x1.data());
    });
    const double ms_hs_1x1_e2e = bench_median_ms(warmup, iters, [&]() {
        pack_matrix_simd(A_i8.data(), A_dr, M, K);
        gemm_dual_rail_harley_seal_1x1(A_dr, BT_dr, C_hs_1x1.data(), M, N);
        clobberMemory(C_hs_1x1.data());
    });
    const double ms_i8_tiled = bench_median_ms(warmup, iters, [&]() {
        gemm_int8_tiled(A_i8.data(), BT_i8.data(), C_i8_tiled.data(), M, K, N);
        clobberMemory(C_i8_tiled.data());
    });
    const double ms_pop_tiled_k = bench_median_ms(warmup, iters, [&]() {
        gemm_dual_rail_popcnt_tiled(A_dr, BT_dr, C_pop_tiled.data(), M, N);
        clobberMemory(C_pop_tiled.data());
    });
    const double ms_pop_tiled_e2e = bench_median_ms(warmup, iters, [&]() {
        pack_matrix_simd(A_i8.data(), A_dr, M, K);
        gemm_dual_rail_popcnt_tiled(A_dr, BT_dr, C_pop_tiled.data(), M, N);
        clobberMemory(C_pop_tiled.data());
    });
#if DR_HAVE_AVX512_POPCNT
    const double ms_i8_512_1x1 = bench_median_ms(warmup, iters, [&]() {
        gemm_int8_avx512_1x1(A_i8.data(), BT_i8.data(), C_i8_512_1x1.data(), M, K, N);
        clobberMemory(C_i8_512_1x1.data());
    });
    const double ms_pop_512_1x1_k = bench_median_ms(warmup, iters, [&]() {
        gemm_dual_rail_avx512_1x1(A_dr_512, BT_dr_512, C_pop_512_1x1.data(), M, N);
        clobberMemory(C_pop_512_1x1.data());
    });
    const double ms_pop_512_1x1_e2e = bench_median_ms(warmup, iters, [&]() {
        pack_matrix_avx512(A_i8.data(), A_dr_512, M, K);
        gemm_dual_rail_avx512_1x1(A_dr_512, BT_dr_512, C_pop_512_1x1.data(), M, N);
        clobberMemory(C_pop_512_1x1.data());
    });
    const double ms_i8_512_tiled = bench_median_ms(warmup, iters, [&]() {
        gemm_int8_avx512_tiled(A_i8.data(), BT_i8.data(), C_i8_512_tiled.data(), M, K, N);
        clobberMemory(C_i8_512_tiled.data());
    });
    const double ms_pop_512_tiled_k = bench_median_ms(warmup, iters, [&]() {
        gemm_dual_rail_avx512_tiled(A_dr_512, BT_dr_512, C_pop_512_tiled.data(), M, N);
        clobberMemory(C_pop_512_tiled.data());
    });
    const double ms_pop_512_tiled_e2e = bench_median_ms(warmup, iters, [&]() {
        pack_matrix_avx512(A_i8.data(), A_dr_512, M, K);
        gemm_dual_rail_avx512_tiled(A_dr_512, BT_dr_512, C_pop_512_tiled.data(), M, N);
        clobberMemory(C_pop_512_tiled.data());
    });
#endif

    auto print_row = [&](const std::string& name, double ms, double baseline_ms) {
        const double gops = (total_ops / (ms / 1000.0)) / 1e9;
        const double speedup = baseline_ms / ms;
        std::cout << "  " << std::left << std::setw(44) << name
                  << std::right << std::fixed << std::setprecision(4) << std::setw(9) << ms << " ms"
                  << std::setprecision(2) << std::setw(10) << gops << " GOPS"
                  << std::setw(8) << speedup << "x\n";
    };

#if DR_ARCH_ARM64
    const char* tile_label = "4x4 NEON";
#elif DR_HAVE_AVX2
    const char* tile_label = "2x4 AVX2";
#else
    const char* tile_label = "Scalar";
#endif

    std::cout << "--- Symmetric 1x1 Comparison (vs 1x1 INT8 Baseline) ---\n";
    print_row("1. INT8 SIMD 1x1 (Baseline)", ms_i8_1x1, ms_i8_1x1);
    print_row("2. Dual-Rail POPCNT 1x1 (Kernel-Only)", ms_pop_1x1_k, ms_i8_1x1);
    print_row("3. Dual-Rail POPCNT 1x1 (End-to-End)", ms_pop_1x1_e2e, ms_i8_1x1);
#if DR_ARCH_ARM64
    print_row("4. Dual-Rail 128-bit NEON 1x1 (Kernel)", ms_neon128_k, ms_i8_1x1);
    print_row("5. Dual-Rail 128-bit NEON 1x1 (End-to-End)", ms_neon128_e2e, ms_i8_1x1);
    print_row("6. Dual-Rail Harley-Seal 1x1 (Kernel-Only)", ms_hs_1x1_k, ms_i8_1x1);
    print_row("7. Dual-Rail Harley-Seal 1x1 (End-to-End)", ms_hs_1x1_e2e, ms_i8_1x1);
    std::cout << "--- Register-Tiled Comparison (" << tile_label << " vs Tiled INT8 Baseline) ---\n";
    print_row(std::string("8. INT8 SIMD Tiled (") + tile_label + " Baseline)", ms_i8_tiled, ms_i8_tiled);
    print_row(std::string("9. Dual-Rail Tiled (") + tile_label + ", Kernel)", ms_pop_tiled_k, ms_i8_tiled);
    print_row(std::string("10. Dual-Rail Tiled (") + tile_label + ", End-to-End)", ms_pop_tiled_e2e, ms_i8_tiled);
#else
    print_row("4. Dual-Rail Harley-Seal 1x1 (Kernel-Only)", ms_hs_1x1_k, ms_i8_1x1);
    print_row("5. Dual-Rail Harley-Seal 1x1 (End-to-End)", ms_hs_1x1_e2e, ms_i8_1x1);
    std::cout << "--- Register-Tiled Comparison (" << tile_label << " vs Tiled INT8 Baseline) ---\n";
    print_row(std::string("6. INT8 SIMD Tiled (") + tile_label + " Baseline)", ms_i8_tiled, ms_i8_tiled);
    print_row(std::string("7. Dual-Rail Tiled (") + tile_label + ", Kernel)", ms_pop_tiled_k, ms_i8_tiled);
    print_row(std::string("8. Dual-Rail Tiled (") + tile_label + ", End-to-End)", ms_pop_tiled_e2e, ms_i8_tiled);
#endif
#if DR_HAVE_AVX512_POPCNT
#  if DR_HAVE_AVX512_VNNI
    const char* i8_512_label = "vpdpbusd";
#  else
    const char* i8_512_label = "AVX512BW";
#  endif
    std::cout << "--- AVX-512 Comparison (" << i8_512_label << " vs vpopcntq + vpternlogq) ---\n";
    print_row(std::string("9.  INT8 AVX-512 1x1 (") + i8_512_label + " Baseline)", ms_i8_512_1x1, ms_i8_512_1x1);
    print_row("10. Dual-Rail AVX-512 1x1 (Kernel-Only)", ms_pop_512_1x1_k, ms_i8_512_1x1);
    print_row("11. Dual-Rail AVX-512 1x1 (End-to-End 512b)", ms_pop_512_1x1_e2e, ms_i8_512_1x1);
    print_row(std::string("12. INT8 AVX-512 Tiled (4x4 ZMM ") + i8_512_label + ")", ms_i8_512_tiled, ms_i8_512_tiled);
    print_row("13. Dual-Rail AVX-512 Tiled (4x4 ZMM, Kern)", ms_pop_512_tiled_k, ms_i8_512_tiled);
    print_row("14. Dual-Rail AVX-512 Tiled (4x4 ZMM, E2E)", ms_pop_512_tiled_e2e, ms_i8_512_tiled);
#endif
    std::cout << "\n";
    return 0;
}

int main() {
    print_environment();
    if (run_suite(256, 512, 256, 5, 50) != 0) return 1;
    if (run_suite(256, 4096, 256, 3, 20) != 0) return 1;
    return 0;
}
