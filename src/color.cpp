#include "internal.h"
#include <map>
namespace hc_cv {
using namespace detail;
namespace {
struct Divisors {
    int s[256]{}, h[256]{};
    constexpr Divisors() {
        for (int i = 1; i < 256; i++) {
            s[i] = ((255 << 12) + i / 2) / i;
            h[i] = ((30 << 12) + i / 2) / i;
        }
    }
};
constexpr Divisors divs;
inline void hsv(int b, int g, int r, u8* d) {
    int v = std::max({b, g, r}), delta = v - std::min({b, g, r});
    int h = v == r ? g - b : v == g ? b - r + 2 * delta : r - g + 4 * delta;
    h = (h * divs.h[delta] + 2048) >> 12;
    d[0] = u8(h < 0 ? h + 180 : h);
    d[1] = u8((delta * divs.s[v] + 2048) >> 12);
    d[2] = u8(v);
}
// Match the rounded 20-bit limited-range NV12 conversion, including clipping before HSV.
struct Chroma {
    int b, g, r;
    Chroma(int u, int v) {
        u -= 128;
        v -= 128;
        b = 2116026 * u + (1 << 19);
        g = -409993 * u - 852492 * v + (1 << 19);
        r = 1673527 * v + (1 << 19);
    }
    inline void convert(int y, u8* d, bool to_hsv) const {
        int l = 1220542 * std::max(0, y - 16);
        auto sat = [l](int c) { return std::clamp((l + c) >> 20, 0, 255); };
        if (to_hsv)
            hsv(sat(b), sat(g), sat(r), d);
        else {
            d[0] = u8(sat(b));
            d[1] = u8(sat(g));
            d[2] = u8(sat(r));
        }
    }
};

#if HC_NEON
// Recover the same Q12 coefficients as the scalar tables. For n/d, d<=255,
// neither numerator can yield an exact half-integer. A correctly rounded FP32
// divide has error < 0.063/d, smaller than the distance (>=0.5/d) to a tie.
inline int32x4_t scale4(uint16x4_t d, float numerator) {
    auto denominator = vcvtq_f32_u32(vmovl_u16(vmax_u16(d, vdup_n_u16(1))));
    return vcvtnq_s32_f32(vdivq_f32(vdupq_n_f32(numerator), denominator));
}
inline int16x8_t scaled(int16x8_t value, uint16x8_t d, float numerator) {
    auto l = vmulq_s32(vmovl_s16(vget_low_s16(value)), scale4(vget_low_u16(d), numerator));
    auto h = vmulq_s32(vmovl_high_s16(value), scale4(vget_high_u16(d), numerator));
    return vcombine_s16(vrshrn_n_s32(l, 12), vrshrn_n_s32(h, 12));
}
inline int16x8_t scaled(int16x8_t value, uint16x8_t d, const int* table) {
    alignas(16) u8 ids[8];
    vst1_u8(ids, vmovn_u16(d));
    const int32x4_t a = {table[ids[0]], table[ids[1]], table[ids[2]], table[ids[3]]};
    const int32x4_t b = {table[ids[4]], table[ids[5]], table[ids[6]], table[ids[7]]};
    auto l = vmulq_s32(vmovl_s16(vget_low_s16(value)), a);
    auto h = vmulq_s32(vmovl_high_s16(value), b);
    return vrshrn_high_n_s32(vrshrn_n_s32(l, 12), h, 12);
}
template <bool useTable> inline uint8x8x3_t hsv8(uint8x8x3_t p) {
    auto b = p.val[0], g = p.val[1], r = p.val[2];
    auto v = vmax_u8(vmax_u8(b, g), r);
    auto diff = vsubl_u8(v, vmin_u8(vmin_u8(b, g), r));
    auto sat = useTable ? scaled(vreinterpretq_s16_u16(diff), vmovl_u8(v), divs.s)
                        : scaled(vreinterpretq_s16_u16(diff), vmovl_u8(v), float(255 << 12));
    auto twice = vaddq_u16(diff, diff);
    auto red = vsubl_u8(g, b);
    auto green = vaddq_u16(vsubl_u8(b, r), twice);
    auto blue = vaddq_u16(vsubl_u8(r, g), vaddq_u16(twice, twice));
    auto hue = vbslq_u16(vceqq_u16(vmovl_u8(v), vmovl_u8(g)), green, blue);
    hue = vbslq_u16(vceqq_u16(vmovl_u8(v), vmovl_u8(r)), red, hue);
    auto h = useTable ? scaled(vreinterpretq_s16_u16(hue), diff, divs.h)
                      : scaled(vreinterpretq_s16_u16(hue), diff, float(30 << 12));
    h = vaddq_s16(h, vreinterpretq_s16_u16(vandq_u16(vcltzq_s16(h), vdupq_n_u16(180))));
    uint8x8x3_t out = {{vmovn_u16(vreinterpretq_u16_s16(h)), vmovn_u16(vreinterpretq_u16_s16(sat)), v}};
    return out;
}
// Split both luma rows into even/odd columns. No chroma replication.
template <bool toHSV> inline void bgr16(const u8* uv, const u8* y0, const u8* y1, u8* dst0, u8* dst1) {
    auto a = vld2_u8(uv);
    auto u = vreinterpretq_s16_u16(vsubl_u8(a.val[0], vdup_n_u8(128)));
    auto v = vreinterpretq_s16_u16(vsubl_u8(a.val[1], vdup_n_u8(128)));
    auto bias = vdupq_n_s32(1 << 19);
    auto cl = vmovl_s16(vget_low_s16(u)), ch = vmovl_high_s16(u), dl = vmovl_s16(vget_low_s16(v)),
         dh = vmovl_high_s16(v);
    auto bl = vmlaq_n_s32(bias, cl, 2116026), bh = vmlaq_n_s32(bias, ch, 2116026);
    auto gl = vmlaq_n_s32(vmlaq_n_s32(bias, cl, -409993), dl, -852492),
         gh = vmlaq_n_s32(vmlaq_n_s32(bias, ch, -409993), dh, -852492);
    auto rl = vmlaq_n_s32(bias, dl, 1673527), rh = vmlaq_n_s32(bias, dh, 1673527);
    auto row = [&](const u8* src, u8* dst) {
        auto lum = vld2_u8(src);
        auto half = [&](uint8x8_t z) {
            auto l = vmovl_u8(vqsub_u8(z, vdup_n_u8(16)));
            auto lo = vmulq_n_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(l))), 1220542);
            auto hi = vmulq_n_s32(vreinterpretq_s32_u32(vmovl_high_u16(l)), 1220542);
            auto channel = [&](int32x4_t c, int32x4_t d) {
                auto p = vshrn_n_s32(vaddq_s32(lo, c), 16);
                return vqshrun_n_s16(vshrn_high_n_s32(p, vaddq_s32(hi, d), 16), 4);
            };
            uint8x8x3_t bgr = {{channel(bl, bh), channel(gl, gh), channel(rl, rh)}};
            if constexpr (toHSV)
                return hsv8<false>(bgr);
            return bgr;
        };
        auto even = half(lum.val[0]), odd = half(lum.val[1]);
        uint8x16x3_t res;
        for (int i = 0; i < 3; ++i) {
            auto z = vzip_u8(even.val[i], odd.val[i]);
            res.val[i] = vcombine_u8(z.val[0], z.val[1]);
        }
        vst3q_u8(dst, res);
    };
    row(y0, dst0);
    row(y1, dst1);
}
// The Q15 coefficients sum to 32768. Rounding the two signed
// differences before adding G is exact, including negative half ties.
inline uint8x8_t gray8(uint8x8x3_t p) {
    auto b = vreinterpretq_s16_u16(vsubl_u8(p.val[0], p.val[1]));
    auto r = vreinterpretq_s16_u16(vsubl_u8(p.val[2], p.val[1]));
    auto lo = vmlal_n_s16(vmull_n_s16(vget_low_s16(b), 3735), vget_low_s16(r), 9798);
    auto hi = vmlal_high_n_s16(vmull_high_n_s16(b, 3735), r, 9798);
    auto d = vrshrn_high_n_s32(vrshrn_n_s32(lo, 15), hi, 15);
    return vadd_u8(p.val[1], vmovn_u16(vreinterpretq_u16_s16(d)));
}
inline uint8x16_t gray16(const u8* src) {
    auto p = vld3q_u8(src);
    return vcombine_u8(
        gray8({{vget_low_u8(p.val[0]), vget_low_u8(p.val[1]), vget_low_u8(p.val[2])}}),
        gray8({{vget_high_u8(p.val[0]), vget_high_u8(p.val[1]), vget_high_u8(p.val[2])}}));
}
#endif

// Spend half of the coarse chroma bounds near neutral U where sensor
// values are concentrated. The final UV + luma test always uses the exact LUT.
inline int uGroup(int u) {
    return u >= 112 && u < 144 ? u - 80 : u >> 3;
}
template <bool compact>
inline void lookup(const Table& t, const u8* uv, const u8* y0, const u8* y1, u8* __restrict d0,
                   u8* __restrict d1, int n) {
    auto bits = t.bits.data();
    auto ids = t.index.data();
    for (int x = 0; x < n; x += 2) {
        unsigned key = (unsigned(uv[x]) << 8) | uv[x + 1];
        const u8* line = bits[compact ? ids[key] : key].data();
        auto bit = [line](unsigned y) { return u8(0u - ((line[y >> 3] >> (y & 7)) & 1)); };
        d0[x] = bit(y0[x]);
        d0[x + 1] = bit(y0[x + 1]);
        d1[x] = bit(y1[x]);
        d1[x + 1] = bit(y1[x + 1]);
    }
}
template <bool compact> void pairImpl(NV12View a, int y, u8* d0, u8* d1, const Table& t) {
    const u8* uv = a.uv + (y / 2) * a.uv_stride;
    const u8* y0 = a.y + y * a.y_stride;
    const u8* y1 = y0 + a.y_stride;
    int x = 0;
    if (t.prefilter) {
#if HC_NEON
        auto lo = vld1q_u8_x4(t.lower), hi = vld1q_u8_x4(t.upper);
#endif
        for (; x + 32 <= a.width; x += 32) {
#if HC_NEON
            auto z = vld2q_u8(uv + x);
            auto local = vsubq_u8(z.val[0], vdupq_n_u8(112));
            auto idx = vbslq_u8(vcltq_u8(local, vdupq_n_u8(32)), vaddq_u8(local, vdupq_n_u8(32)),
                                vshrq_n_u8(z.val[0], 3));
            auto test = vandq_u8(vcgeq_u8(z.val[1], vqtbl4q_u8(lo, idx)),
                                 vcleq_u8(z.val[1], vqtbl4q_u8(hi, idx)));
            // Test contains 0xff for each candidate UV pair. For sparse mixed
            // blocks, decode the lane bitmask instead of probing all 16 rows.
            unsigned hits = u8(0 - vaddvq_u8(test));
            bool possible = hits != 0;
            if (hits > 8) {
                // If all surviving lanes share a UV pair, the complete
                // 256-bit Y rule fits in two NEON registers.
                auto u = vmaxvq_u8(vandq_u8(z.val[0], test));
                auto v = vmaxvq_u8(vandq_u8(z.val[1], test));
                auto diff =
                    vorrq_u8(veorq_u8(z.val[0], vdupq_n_u8(u)), veorq_u8(z.val[1], vdupq_n_u8(v)));
                if (!vmaxvq_u8(vandq_u8(test, diff))) {
                    unsigned key = unsigned(u) * 256 + v;
                    const auto line = vld1q_u8_x2(t.bits[compact ? t.index[key] : key].data());
                    auto emit = [&](const u8* src, u8* dst, uint8x16_t valid) {
                        auto lum = vld1q_u8(src);
                        auto bits = vqtbl2q_u8(line, vshrq_n_u8(lum, 3));
                        auto idx = vandq_u8(lum, vdupq_n_u8(7));
                        auto mask = vshlq_u8(vdupq_n_u8(1), vreinterpretq_s8_u8(idx));
                        vst1q_u8(dst, vandq_u8(valid, vtstq_u8(bits, mask)));
                    };
                    auto first = vzip1q_u8(test, test), last = vzip2q_u8(test, test);
                    emit(y0 + x, d0 + x, first);
                    emit(y1 + x, d1 + x, first);
                    emit(y0 + x + 16, d0 + x + 16, last);
                    emit(y1 + x + 16, d1 + x + 16, last);
                    continue;
                }
            }
            if (hits && hits <= 8) {
                std::memset(d0 + x, 0, 32);
                std::memset(d1 + x, 0, 32);
                auto bits =
                    vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(test), 4)), 0) &
                    UINT64_C(0x1111111111111111);
                while (bits) {
                    int i = x + __builtin_ctzll(bits) / 2;
                    lookup<compact>(t, uv + i, y0 + i, y1 + i, d0 + i, d1 + i, 2);
                    bits &= bits - 1;
                }
                continue;
            }
#else
            bool possible = false;
            for (int i = x; i < x + 32; i += 2) {
                unsigned k = uGroup(uv[i]);
                if (t.lower[k] <= uv[i + 1] && uv[i + 1] <= t.upper[k]) {
                    possible = true;
                    break;
                }
            }
#endif
            if (!possible) {
                std::memset(d0 + x, 0, 32);
                std::memset(d1 + x, 0, 32);
            } else
                lookup<compact>(t, uv + x, y0 + x, y1 + x, d0 + x, d1 + x, 32);
        }
    }
    lookup<compact>(t, uv + x, y0 + x, y1 + x, d0 + x, d1 + x, a.width - x);
}
} // namespace

Status cvtColor(ConstImageView a, ImageView d, ColorCode code) noexcept {
    bool gray = code == ColorCode::BGR2GRAY, expand = code == ColorCode::GRAY2BGR;
    if ((!gray && !expand && code != ColorCode::BGR2HSV) || !pair(a, d, expand ? 1 : 3, gray ? 1 : 3))
        return invalid;
    for (int y = 0; y < a.height; y++) {
        const u8* s = a.data + y * a.stride;
        u8* p = d.data + y * d.stride;
        int x = 0;
        if (gray) {
#if HC_NEON
            for (; x + 16 <= a.width; x += 16)
                vst1q_u8(p + x, gray16(s + 3 * x));
            if (x + 8 <= a.width) {
                vst1_u8(p + x, gray8(vld3_u8(s + 3 * x)));
                x += 8;
            }
#endif
            for (; x < a.width; x++)
                p[x] = u8((3735 * s[x * 3] + 19235 * s[x * 3 + 1] + 9798 * s[x * 3 + 2] + 16384) >> 15);
        } else if (expand) {
#if HC_NEON
            for (; x + 16 <= a.width; x += 16) {
                auto v = vld1q_u8(s + x);
                uint8x16x3_t bgr = {{v, v, v}};
                vst3q_u8(p + 3 * x, bgr);
            }
#endif
            for (; x < a.width; x++)
                p[3 * x] = p[3 * x + 1] = p[3 * x + 2] = s[x];
        } else {
#if HC_NEON
            for (; x + 8 <= a.width; x += 8, s += 24, p += 24)
                vst3_u8(p, hsv8<true>(vld3_u8(s)));
#endif
            for (; x < a.width; x++, s += 3, p += 3)
                hsv(s[0], s[1], s[2], p);
        }
    }
    return ok;
}

Status bgrGrayThreshold(ConstImageView a, ImageView d, u8 cutoff, u8 maximum, bool inverse) noexcept {
    if (!pair(a, d, 3, 1))
        return invalid;
    int limit = int(cutoff) * 32768 + 16384;
    for (int y = 0; y < a.height; ++y) {
        auto src = a.data + y * a.stride;
        auto dst = d.data + y * d.stride;
        int x = 0;
#if HC_NEON
        auto flip = vdupq_n_u8(inverse ? 255 : 0);
        for (; x + 16 <= a.width; x += 16) {
            auto cmp = vcgtq_u8(gray16(src + 3 * x), vdupq_n_u8(cutoff));
            vst1q_u8(dst + x, vandq_u8(veorq_u8(cmp, flip), vdupq_n_u8(maximum)));
        }
#endif
        for (; x < a.width; ++x) {
            auto s = src + 3 * x;
            int sum = 3735 * s[0] + 19235 * s[1] + 9798 * s[2];
            dst[x] = ((sum >= limit) != inverse) ? maximum : 0;
        }
    }
    return ok;
}

detail::BgrPlan::BgrPlan(Rules r) : rules(r) {
    // Factor up to eight boxes into three independent 256-entry bit sets.
    // A rule survives only when the same bit is set on all three axes.
    compact = r.include_count <= 8 && r.exclude_count <= 8 - r.include_count;
    if (compact) {
        include = (1u << r.include_count) - 1;
        for (std::size_t i = 0; i < r.include_count + r.exclude_count; i++) {
            auto& box = i < r.include_count ? r.include[i] : r.exclude[i - r.include_count];
            for (int k = 0; k < 3; k++)
                for (int c = box.low[k]; c <= box.high[k]; ++c)
                    axes[k][c] |= 1u << i;
        }
    }
    for (std::size_t i = 0; i < r.include_count; ++i) {
        const auto& box = r.include[i];
        minV = std::min(minV, int(box.low[2]));
        maxV = std::max(maxV, int(box.high[2]));
        minS = std::min(minS, int(box.low[1]));
        green &= box.low[0] > 30 && box.high[0] < 90;
    }
}
template <bool packed> void detail::BgrPlan::apply(const u8* src, u8* dst, int width) const {
    int bytes = packed ? ((width + 63) / 64) * 8 : width;
    if (packed || minV > maxV)
        std::memset(dst, 0, bytes);
    if (minV > maxV)
        return;
    auto emit = [&](int x, bool hit) {
        if constexpr (packed)
            dst[x / 8] |= u8(unsigned(hit) << (x % 8));
        else
            dst[x] = hit ? 255 : 0;
    };
    auto test = [&](int x) {
        u8 pixel[3];
        hsv(src[3 * x], src[3 * x + 1], src[3 * x + 2], pixel);
        if (!compact)
            return matches(pixel, 3, rules);
        unsigned bits = axes[0][pixel[0]] & axes[1][pixel[1]] & axes[2][pixel[2]];
        return (bits & include) != 0 && (bits & ~include) == 0;
    };
    int x = 0;
#if HC_NEON
    // A conservative bound on S: rounding Q12 and then S costs at
    // most 0.532. Only reject when even that upper bound is too low.
    auto scale = vdupq_n_u8(std::max(0, minS - 1));
    for (; x + 16 <= width; x += 16) {
        auto p = vld3q_u8(src + 3 * x);
        auto v = vmaxq_u8(vmaxq_u8(p.val[0], p.val[1]), p.val[2]);
        auto lo = vminq_u8(vminq_u8(p.val[0], p.val[1]), p.val[2]);
        auto keep = vcleq_u8(vsubq_u8(v, vdupq_n_u8(minV)), vdupq_n_u8(maxV - minV));
        // With a tie for the maximum the hue is 0, 30, 90 or 150.
        // All are outside an include interval contained in [31,89].
        if (green)
            keep = vandq_u8(keep, vcgtq_u8(p.val[1], vmaxq_u8(p.val[0], p.val[2])));
        auto dl = vmull_u8(vget_low_u8(v), vget_low_u8(scale));
        auto dh = vmull_high_u8(v, scale);
        auto lower = vshrn_high_n_u16(vshrn_n_u16(dl, 8), dh, 8);
        keep = vandq_u8(keep, vcgeq_u8(vsubq_u8(v, lo), lower));
        auto bits = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(keep), 4)), 0) &
                    UINT64_C(0x1111111111111111);
        if constexpr (!packed)
            vst1q_u8(dst + x, vdupq_n_u8(0));
        while (bits) {
            int i = x + __builtin_ctzll(bits) / 4;
            if (green && compact) {
                auto q = src + 3 * i;
                int delta = q[1] - std::min(q[0], q[2]);
                int hue = ((q[0] - q[2] + 2 * delta) * divs.h[delta] + 2048) >> 12;
                int sat = (delta * divs.s[q[1]] + 2048) >> 12;
                unsigned bits = axes[0][hue] & axes[1][sat] & axes[2][q[1]];
                emit(i, (bits & include) && !(bits & ~include));
            } else
                emit(i, test(i));
            bits &= bits - 1;
        }
    }
#endif
    for (; x < width; ++x)
        emit(x, test(x));
}

template void detail::BgrPlan::apply<true>(const u8*, u8*, int) const;
Status bgrToMask(ConstImageView a, ImageView d, Rules r) noexcept {
    if (!pair(a, d, 3, 1) || !valid(r))
        return invalid;

    const BgrPlan plan(r);
    for (int y = 0; y < a.height; ++y)
        plan.apply<false>(a.data + y * a.stride, d.data + y * d.stride, a.width);
    return ok;
}

Status cvtColor(NV12View a, ImageView d, ColorCode code) noexcept {
    bool gray = code == ColorCode::NV122GRAY, to_hsv = code == ColorCode::NV122HSV;
    if ((!gray && !to_hsv && code != ColorCode::NV122BGR) || !pair(a, d, gray ? 1 : 3))
        return invalid;
    if (gray) {
        if (a.y_stride == std::size_t(a.width) && d.stride == a.y_stride)
            std::memcpy(d.data, a.y, a.y_stride * a.height);
        else
            for (int y = 0; y < a.height; ++y)
                std::memcpy(d.data + y * d.stride, a.y + y * a.y_stride, a.width);
        return ok;
    }
    for (int y = 0; y < a.height; y += 2) {
        auto y0 = a.y + y * a.y_stride, y1 = y0 + a.y_stride;
        auto uv = a.uv + (y / 2) * a.uv_stride;
        auto d0 = d.data + y * d.stride, d1 = d0 + d.stride;
        int x = 0;
#if HC_NEON
        if (to_hsv) {
            for (; x + 16 <= a.width; x += 16)
                bgr16<true>(uv + x, y0 + x, y1 + x, d0 + 3 * x, d1 + 3 * x);
        } else {
            for (; x + 16 <= a.width; x += 16)
                bgr16<false>(uv + x, y0 + x, y1 + x, d0 + 3 * x, d1 + 3 * x);
        }
#endif
        for (; x < a.width; x += 2) {
            Chroma c(uv[x], uv[x + 1]);
            for (int j = x; j < x + 2; j++) {
                c.convert(y0[j], d0 + 3 * j, to_hsv);
                c.convert(y1[j], d1 + 3 * j, to_hsv);
            }
        }
    }
    return ok;
}

ColorLUT::~ColorLUT() {
    delete Access::table(*this);
}
std::size_t ColorLUT::bytes() const noexcept {
    auto* t = Access::table(*this);
    return t ? t->bits.capacity() * 32 + t->index.capacity() * 2 + 128 : 0;
}
Status ColorLUT::build(Rules r, TableMode mode, bool prefilter) noexcept {
    if (!valid(r) || (mode != TableMode::Compact && mode != TableMode::Direct))
        return invalid;
    try {
        auto t = std::make_unique<Table>();
        t->prefilter = prefilter;
        std::memset(t->lower, 255, 64);
        std::memset(t->upper, 0, 64);
        std::map<Bits, std::uint16_t> dictionary;
        if (mode == TableMode::Compact)
            t->index.resize(65536);
        else
            t->bits.reserve(65536);
        for (int u = 0; u < 256; u++)
            for (int v = 0; v < 256; v++) {
                Bits bits{};
                Chroma c(u, v);
                for (int y = 0; y < 256; y++) {
                    u8 pixel[3];
                    c.convert(y, pixel, true);
                    if (matches(pixel, 3, r))
                        bits[y >> 3] |= u8(1u << (y & 7));
                }
                if (bits != Bits{}) {
                    t->lower[uGroup(u)] = std::min(t->lower[uGroup(u)], u8(v));
                    t->upper[uGroup(u)] = std::max(t->upper[uGroup(u)], u8(v));
                }
                if (mode == TableMode::Compact) {
                    auto it = dictionary.emplace(bits, std::uint16_t(t->bits.size()));
                    if (it.second)
                        t->bits.push_back(bits);
                    t->index[u * 256 + v] = it.first->second;
                } else
                    t->bits.push_back(bits);
            }
        t->bits.shrink_to_fit();
        delete Access::table(*this);
        impl_ = t.release();
        return ok;
    } catch (...) {
        return Status::AllocationFailed;
    }
}
void detail::maskPair(NV12View a, int y, u8* d0, u8* d1, const Table& t) {
    if (t.index.empty())
        pairImpl<false>(a, y, d0, d1, t);
    else
        pairImpl<true>(a, y, d0, d1, t);
}
Status nv12ToMask(NV12View a, ImageView d, const ColorLUT& lut, Workspace* w) noexcept {
    if (!pair(a, d, 1))
        return invalid;
    auto* t = Access::table(lut);
    if (!t)
        return Status::NotReady;
    auto task = [&](int begin, int end, u8*) {
        for (int y = begin; y < end; y += 2)
            maskPair(a, y, d.data + y * d.stride, d.data + (y + 1) * d.stride, *t);
    };
    if (w) {
        auto* pool = Access::pool(*w);
        auto status = check(pool, a.width, a.height);
        if (status != ok)
            return status;
        pool->stripes(a.height, task);
    } else
        task(0, a.height, nullptr);
    return ok;
}
} // namespace hc_cv
