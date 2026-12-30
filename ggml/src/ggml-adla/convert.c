// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Memory to memory data type conversion, see convert.h.

#include "convert.h"

#include <stdint.h>
#include <string.h>

#if defined(__aarch64__)
#  include <arm_neon.h>
#  define ADLA_NEON 1
#else
#  define ADLA_NEON 0
#endif

static size_t dtype_size(adla_dtype t) {
    switch (t) {
        case ADLA_DT_U8:
        case ADLA_DT_I8:   return 1;
        case ADLA_DT_U16:
        case ADLA_DT_I16:
        case ADLA_DT_F16:
        case ADLA_DT_BF16: return 2;
        case ADLA_DT_U32:
        case ADLA_DT_I32:
        case ADLA_DT_F32:  return 4;
        case ADLA_DT_U64:
        case ADLA_DT_I64:  return 8;
        default:           return 0;
    }
}

// f32 -> f16 with round to nearest even, written as bits so it needs no fp16 unit.
static uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t man = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return (uint16_t) (sign | 0x7C00u | (man ? 0x200u : 0u));
    }
    int32_t e = (int32_t) exp - 127 + 15;
    if (e >= 0x1F) {
        return (uint16_t) (sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return (uint16_t) sign;
        }
        man |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t half = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) {
            half++;
        }
        return (uint16_t) (sign | half);
    }
    uint32_t half = ((uint32_t) e << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
        half++;
    }
    return (uint16_t) (sign | half);
}

static float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            // subnormal: normalise
            uint32_t m = man;
            int e = -1;
            do {
                m <<= 1;
                e++;
            } while ((m & 0x400u) == 0);
            bits = sign | ((uint32_t) (127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

int adla_convert_identity(adla_dtype from, adla_dtype to) {
    return from == to || (from == ADLA_DT_F32 && to == ADLA_DT_F32);
}

int adla_convert(adla_dtype from, adla_dtype to, const void * in, void * out, size_t count) {
    if (!in || !out || count == 0) {
        return -1;
    }
    if (adla_convert_identity(from, to)) {
        memcpy(out, in, count * dtype_size(from));
        return 0;
    }
    size_t i = 0;

    if (from == ADLA_DT_F32 && to == ADLA_DT_F16) {
        const float * src = (const float *) in;
        uint16_t * dst = (uint16_t *) out;
#if ADLA_NEON
        // vcvt needs the fp16 arithmetic extension; the bit path below is exact too
#  if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        for (; i + 4 <= count; i += 4) {
            vst1_f16((float16_t *) (dst + i), vcvt_f16_f32(vld1q_f32(src + i)));
        }
#  endif
#endif
        for (; i < count; i++) {
            dst[i] = f32_to_f16_bits(src[i]);
        }
        return 0;
    }
    if (from == ADLA_DT_F16 && to == ADLA_DT_F32) {
        const uint16_t * src = (const uint16_t *) in;
        float * dst = (float *) out;
#if ADLA_NEON
#  if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        for (; i + 4 <= count; i += 4) {
            vst1q_f32(dst + i, vcvt_f32_f16(vld1_f16((const float16_t *) (src + i))));
        }
#  endif
#endif
        for (; i < count; i++) {
            dst[i] = f16_bits_to_f32(src[i]);
        }
        return 0;
    }

    // integer widening: the destination is always the wider type
#define ADLA_WIDEN(SRC, DST, LOAD_VEC, STORE_VEC, WIDE_VEC)                              \
    do {                                                                                 \
        const SRC * src = (const SRC *) in;                                              \
        DST * dst = (DST *) out;                                                         \
        for (; i + 8 <= count; i += 8) {                                                 \
            vst1q_##STORE_VEC(dst + i,                                                   \
                              WIDE_VEC(vld1_##LOAD_VEC((const SRC *) (src + i))));        \
        }                                                                                \
        for (; i < count; i++) {                                                         \
            dst[i] = (DST) src[i];                                                       \
        }                                                                                \
        return 0;                                                                        \
    } while (0)

#if ADLA_NEON
    if (from == ADLA_DT_I8 && to == ADLA_DT_I16)  { ADLA_WIDEN(int8_t,  int16_t,  s8,  s16, vmovl_s8);  }
    if (from == ADLA_DT_U8 && to == ADLA_DT_U16)  { ADLA_WIDEN(uint8_t, uint16_t, u8,  u16, vmovl_u8);  }
    if (from == ADLA_DT_I16 && to == ADLA_DT_I32) { ADLA_WIDEN(int16_t, int32_t,  s16, s32, vmovl_s16); }
    if (from == ADLA_DT_U16 && to == ADLA_DT_U32) { ADLA_WIDEN(uint16_t,uint32_t, u16, u32, vmovl_u16); }
    if (from == ADLA_DT_I32 && to == ADLA_DT_I64) { ADLA_WIDEN(int32_t, int64_t,  s32, s64, vmovl_s32); }
    if (from == ADLA_DT_U32 && to == ADLA_DT_U64) { ADLA_WIDEN(uint32_t,uint64_t, u32, u64, vmovl_u32); }
#undef ADLA_WIDEN
#endif

    // scalar fallback for every other allowed widening pair
    {
        const int ss = (from == ADLA_DT_I8 || from == ADLA_DT_U8) ? 1
                     : (from == ADLA_DT_I16 || from == ADLA_DT_U16) ? 2
                     : (from == ADLA_DT_I32 || from == ADLA_DT_U32) ? 4
                     : (from == ADLA_DT_I64 || from == ADLA_DT_U64) ? 8 : 0;
        const int ds = (to == ADLA_DT_I8 || to == ADLA_DT_U8) ? 1
                     : (to == ADLA_DT_I16 || to == ADLA_DT_U16) ? 2
                     : (to == ADLA_DT_I32 || to == ADLA_DT_U32) ? 4
                     : (to == ADLA_DT_I64 || to == ADLA_DT_U64) ? 8 : 0;
        if (ss == 0 || ds == 0 || ds <= ss) {
            return -1;
        }
        const int is_signed = (from == ADLA_DT_I8 || from == ADLA_DT_I16 ||
                               from == ADLA_DT_I32 || from == ADLA_DT_I64);
        const int to_signed = (to == ADLA_DT_I8 || to == ADLA_DT_I16 ||
                               to == ADLA_DT_I32 || to == ADLA_DT_I64);
        if (is_signed != to_signed) {
            return -1;  // a sign change is not a widening step
        }
        for (; i < count; i++) {
            int64_t v;
            if (is_signed) {
                if (ss == 1)      v = ((const int8_t *) in)[i];
                else if (ss == 2) v = ((const int16_t *) in)[i];
                else if (ss == 4) v = ((const int32_t *) in)[i];
                else              v = ((const int64_t *) in)[i];
            } else {
                if (ss == 1)      v = ((const uint8_t *) in)[i];
                else if (ss == 2) v = ((const uint16_t *) in)[i];
                else if (ss == 4) v = ((const uint32_t *) in)[i];
                else              v = (int64_t) ((const uint64_t *) in)[i];
            }
            if (ds == 2)      ((int16_t *) out)[i] = (int16_t) v;
            else if (ds == 4) ((int32_t *) out)[i] = (int32_t) v;
            else              ((int64_t *) out)[i] = v;
        }
        return 0;
    }
}
