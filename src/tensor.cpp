#include "internal.h"

namespace hc_cv {
using namespace detail;
namespace {
enum class Decode { Labels, Mask, Threshold };
int elementSize(ScalarType s) {
    switch (s) {
    case ScalarType::U8:
    case ScalarType::S8:
        return 1;
    case ScalarType::F16:
        return 2;
    case ScalarType::F32:
        return 4;
    }
    return 0;
}
float halfValue(const u8* p) {
    std::uint16_t h;
    std::memcpy(&h, p, 2);
    unsigned e = (h >> 10) & 31, m = h & 1023;
    if (!e)
        return (h & 0x8000 ? -float(m) : float(m)) * 0x1p-24f;
    std::uint32_t bits = ((h & 0x8000u) << 16) | ((e == 31 ? 255 : e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
} // namespace
bool detail::normalizeTensor(TensorView& a, std::size_t& extent) {
    int bytes = elementSize(a.type);
    if (!bytes || !a.data || !dimensions(a.width, a.height) || a.channels < 1 || a.channels > 256 ||
        (a.layout != Layout::NCHW && a.layout != Layout::NHWC))
        return false;
    const bool planar = a.layout == Layout::NCHW;
    std::size_t row = std::size_t(a.width) * bytes * (planar ? 1 : a.channels);
    if (!a.row_stride)
        a.row_stride = row;
    auto data = static_cast<const u8*>(a.data);
    if (!span(data, a.height, a.row_stride, row))
        return false;
    extent = (a.height - 1) * a.row_stride + row;
    if (planar) {
        if (!a.plane_stride)
            a.plane_stride = a.row_stride * a.height;
        if (!span(data, a.channels, a.plane_stride, extent))
            return false;
        extent += (a.channels - 1) * a.plane_stride;
    } else if (a.plane_stride)
        return false;
    if (bytes > 1 && (a.scale || a.zero_point))
        return false;
    for (int c = 0; c < a.channels; c++) {
        if (a.scale && (!std::isfinite(a.scale[c]) || a.scale[c] <= 0))
            return false;
        if (a.zero_point &&
            (a.type == ScalarType::S8 ? (a.zero_point[c] < -128 || a.zero_point[c] > 127)
                                      : (a.zero_point[c] < 0 || a.zero_point[c] > 255)))
            return false;
    }
    return true;
}
ThresholdPlan detail::thresholdPlan(TensorView a, float cutoff) {
    if (a.type == ScalarType::S8 || a.type == ScalarType::U8) {
        // Positive scale makes this predicate monotone. Find the first
        // accepted byte using the exact FP32 dequantization, including ties.
        const int offset = a.type == ScalarType::S8 ? 128 : 0,
                  zero = a.zero_point ? a.zero_point[0] : 0;
        const float scale = a.scale ? a.scale[0] : 1.f;
        int lo = 0, hi = 256;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (float(mid - offset - zero) * scale > cutoff)
                hi = mid;
            else
                lo = mid + 1;
        }

        return {cutoff, lo};
    }
    if (a.type == ScalarType::F16) {
        // IEEE binary16 in increasing order: complement negatives, flip
        // the sign bit of positives. NaNs fall outside [-inf, +inf].
        constexpr int positiveInf = 0xfc00;
        int lo = 0x03ff, hi = positiveInf;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            std::uint16_t raw = mid ^ (mid < 0x8000 ? 0xffff : 0x8000);
            if (halfValue(reinterpret_cast<const u8*>(&raw)) > cutoff)
                hi = mid;
            else
                lo = mid + 1;
        }

        return {cutoff, lo};
    }
    return {cutoff, 0};
}
namespace {
template <ScalarType type, bool packed>
void cutRow(const u8* src, int width, ThresholdPlan plan, u8* dst) {
    constexpr bool byte = type == ScalarType::U8 || type == ScalarType::S8;
    constexpr int sign = type == ScalarType::S8 ? 128 : 0;
    if constexpr (byte) {
        if (plan.first == 0 || plan.first == 256) {
            std::memset(dst, plan.first == 0 ? 255 : 0, packed ? ((width + 63) / 64) * 8 : width);
            return;
        }
    }
    int x = 0;
#if HC_NEON
    auto block = [&](int at) {
        if constexpr (byte) {
            auto v = vld1q_u8(src + at);
            if constexpr (type == ScalarType::S8)
                return vcgeq_s8(vreinterpretq_s8_u8(v), vdupq_n_s8(plan.first - sign));
            return vcgeq_u8(v, vdupq_n_u8(plan.first));
        } else if constexpr (type == ScalarType::F16) {
            auto compare = [&](int i) {
                auto v = vreinterpretq_u16_u8(vld1q_u8(src + 2 * i));
                auto flip = vorrq_u16(vdupq_n_u16(0x8000), vcltzq_s16(vreinterpretq_s16_u16(v)));
                auto key = veorq_u16(v, flip);
                return vmovn_u16(vcleq_u16(vsubq_u16(key, vdupq_n_u16(plan.first)),
                                           vdupq_n_u16(0xfc00 - plan.first)));
            };
            return vcombine_u8(compare(at), compare(at + 8));
        } else {
            if constexpr (packed) {
                if (at + 128 < width)
                    __builtin_prefetch(src + 4 * (at + 128), 0, 3);
            }
            // Each predicate is either 32 zeros or 32 ones. Unzip
            // the low halves directly, then select one byte per pixel.
            auto test = [&](int i) {
                return vreinterpretq_u16_u32(vcgtq_f32(
                    vreinterpretq_f32_u8(vld1q_u8(src + at * 4 + i * 16)), vdupq_n_f32(plan.cutoff)));
            };
            auto low = vuzp1q_u16(test(0), test(1)), high = vuzp1q_u16(test(2), test(3));
            return vuzp1q_u8(vreinterpretq_u8_u16(low), vreinterpretq_u8_u16(high));
        }
    };
    if constexpr (packed) {
        for (; x + 64 <= width; x += 64) {
            auto a = block(x), b = block(x + 16), c = block(x + 32), d = block(x + 48);
            vst1_u8(dst + x / 8, pack64(a, b, c, d));
        }
    } else {
        for (; x + 16 <= width; x += 16)
            vst1q_u8(dst + x, block(x));
    }
#endif
    auto testPixel = [&](int i) {
        if constexpr (byte)
            return (src[i] ^ sign) >= plan.first;
        else if constexpr (type == ScalarType::F16)
            return halfValue(src + 2 * i) > plan.cutoff;
        else {
            float value;
            std::memcpy(&value, src + 4 * i, 4);
            return value > plan.cutoff;
        }
    };
    if constexpr (packed) {
        for (; x < width; x += 64) {
            std::uint64_t word = 0;
            for (int j = 0; j < std::min(64, width - x); ++j)
                word |= std::uint64_t(testPixel(x + j)) << j;
            std::memcpy(dst + x / 8, &word, 8);
        }
    } else
        for (; x < width; ++x)
            dst[x] = testPixel(x) ? 255 : 0;
}
template <bool packed> void thresholdRow(TensorView a, int y, ThresholdPlan plan, u8* dst) {
    auto p = static_cast<const u8*>(a.data) + y * a.row_stride;
    switch (a.type) {
    case ScalarType::S8:
        return cutRow<ScalarType::S8, packed>(p, a.width, plan, dst);
    case ScalarType::U8:
        return cutRow<ScalarType::U8, packed>(p, a.width, plan, dst);
    case ScalarType::F16:
        return cutRow<ScalarType::F16, packed>(p, a.width, plan, dst);
    case ScalarType::F32:
        return cutRow<ScalarType::F32, packed>(p, a.width, plan, dst);
    }
}
#if HC_NEON
// For a requested class only, two maxima suffice. Ties with earlier
// channels lose, while ties with later channels win.
template <ScalarType type>
void maskBlock(const u8* p, std::size_t dc, int channels, int cls, u8* out, int ahead) {
    auto load = [&](int c) {
        const auto ptr = p + c * dc;
        __builtin_prefetch(ptr + ahead, 0, 0);
        return vld1q_u8_x4(ptr);
    };
    auto maximum = [&](int first, int last) {
        auto best = load(first);
        for (int c = first + 1; c < last; ++c) {
            auto v = load(c);
            for (int j = 0; j < 4; ++j) {
                if constexpr (type == ScalarType::S8)
                    best.val[j] = vreinterpretq_u8_s8(
                        vmaxq_s8(vreinterpretq_s8_u8(best.val[j]), vreinterpretq_s8_u8(v.val[j])));
                else
                    best.val[j] = vmaxq_u8(best.val[j], v.val[j]);
            }
        }
        return best;
    };
    auto target = load(cls);
    uint8x16x4_t mask;
    for (int j = 0; j < 4; ++j)
        mask.val[j] = vdupq_n_u8(255);
    if (cls) {
        auto before = maximum(0, cls);
        for (int j = 0; j < 4; ++j) {
            if constexpr (type == ScalarType::S8)
                mask.val[j] =
                    vcgtq_s8(vreinterpretq_s8_u8(target.val[j]), vreinterpretq_s8_u8(before.val[j]));
            else
                mask.val[j] = vcgtq_u8(target.val[j], before.val[j]);
        }
    }
    if (cls + 1 < channels) {
        auto after = maximum(cls + 1, channels);
        for (int j = 0; j < 4; ++j) {
            uint8x16_t lose;
            if constexpr (type == ScalarType::S8)
                lose = vcgtq_s8(vreinterpretq_s8_u8(after.val[j]), vreinterpretq_s8_u8(target.val[j]));
            else
                lose = vcgtq_u8(after.val[j], target.val[j]);
            mask.val[j] = vbicq_u8(mask.val[j], lose);
        }
    }
    vst1q_u8_x4(out, mask);
}
#endif
template <ScalarType type>
void decodeRows(TensorView a, ImageView d, Decode op, u8 cls, int begin, int end) {
    constexpr bool integer = type == ScalarType::S8 || type == ScalarType::U8;
    constexpr int bytes = integer ? 1 : type == ScalarType::F16 ? 2 : 4;
    const bool planar = a.layout == Layout::NCHW;
    const auto dx = std::size_t(planar ? 1 : a.channels) * bytes;
    const auto dc = planar ? a.plane_stride : std::size_t(bytes);
    auto at = [&](const u8* p, int c) {
        p += c * dc;
        if constexpr (integer) {
            int v = type == ScalarType::S8 ? int(std::int8_t(*p)) : int(*p);
            return float(v - (a.zero_point ? a.zero_point[c] : 0)) * (a.scale ? a.scale[c] : 1.f);
        } else if constexpr (type == ScalarType::F16)
            return halfValue(p);
        else {
            float f;
            std::memcpy(&f, p, 4);
            return f;
        }
    };
#if HC_NEON
    // If FP32 dequantization can overflow, distinct codes can tie at infinity.
    bool uniform = !a.scale || a.scale[0] <= std::numeric_limits<float>::max() / 256.f;
    for (int c = 1; c < a.channels; c++)
        uniform &= (!a.scale || a.scale[0] == a.scale[c]) &&
                   (!a.zero_point || a.zero_point[0] == a.zero_point[c]);
#endif
    constexpr int lookahead = 128;
    // Tight planes form a single stream per stripe. Preserve the original
    // plane stride and avoid new partial cache lines at every row boundary.
    const bool tight = integer && planar && a.row_stride == std::size_t(a.width) &&
                       d.stride == a.row_stride &&
                       std::int64_t(a.width) * (end - begin) <= INT32_MAX - lookahead;
    const int rows = tight ? end - begin : 1;
    const int width = a.width * rows;
    for (int y = begin; y < end; y += rows) {
        auto row = static_cast<const u8*>(a.data) + y * a.row_stride;
        auto out = d.data + y * d.stride;
        int x = 0;
#if HC_NEON
        if constexpr (integer) {
            if (uniform && planar) {
                // Read a complete cache line per plane before switching
                // channels. A small stride within a tile avoids repeatedly
                // evicting partially consumed lines at page-aligned pitches.
                if (op == Decode::Mask)
                    for (; x + 64 <= width; x += 64)
                        maskBlock<type>(row + x, dc, a.channels, cls, out + x,
                                        x + lookahead < width ? lookahead : 0);
                for (; x + 64 <= width; x += 64) {
                    const int ahead = x + lookahead < width ? lookahead : 0;
                    __builtin_prefetch(row + x + ahead, 0, 0);
                    auto best = vld1q_u8_x4(row + x);
                    uint8x16x4_t ids{};
                    for (int c = 1; c < a.channels; c++) {
                        __builtin_prefetch(row + x + c * dc + ahead, 0, 0);
                        auto v = vld1q_u8_x4(row + x + c * dc);
                        auto label = vdupq_n_u8(c);
                        for (int j = 0; j < 4; j++) {
                            uint8x16_t greater;
                            if constexpr (type == ScalarType::S8) {
                                auto a0 = vreinterpretq_s8_u8(v.val[j]),
                                     b0 = vreinterpretq_s8_u8(best.val[j]);
                                greater = vcgtq_s8(a0, b0);
                                best.val[j] = vreinterpretq_u8_s8(vmaxq_s8(a0, b0));
                            } else {
                                greater = vcgtq_u8(v.val[j], best.val[j]);
                                best.val[j] = vmaxq_u8(v.val[j], best.val[j]);
                            }
                            ids.val[j] = vbslq_u8(greater, label, ids.val[j]);
                        }
                    }
                    vst1q_u8_x4(out + x, ids);
                }
            }
            if (uniform && (planar || a.channels == 4 || a.channels == 2)) {
                const auto sign = vdupq_n_u8(type == ScalarType::S8 ? 128 : 0);
                for (; x + 16 <= width; x += 16) {
                    auto p = row + x * dx;
                    uint8x16_t best, index = vdupq_n_u8(0);
                    auto compare = [&](uint8x16_t v, int c) {
                        auto score = veorq_u8(sign, v);
                        index = vbslq_u8(vcgtq_u8(score, best), vdupq_n_u8(c), index);
                        best = vmaxq_u8(score, best);
                    };
                    if (planar) {
                        best = veorq_u8(sign, vld1q_u8(p));
                        for (int c = 1; c < a.channels; c++)
                            compare(vld1q_u8(p + c * dc), c);
                    } else if (a.channels == 4) {
                        auto v = vld4q_u8(p);
                        best = veorq_u8(sign, v.val[0]);
                        for (int c = 1; c < 4; c++)
                            compare(v.val[c], c);
                    } else {
                        auto v = vld2q_u8(p);
                        best = veorq_u8(sign, v.val[0]);
                        compare(v.val[1], 1);
                    }
                    vst1q_u8(out + x, op == Decode::Labels ? index : vceqq_u8(index, vdupq_n_u8(cls)));
                }
            }
        } else if constexpr (type == ScalarType::F32) {
            if (planar || a.channels == 1) {
                for (; x + 4 <= a.width; x += 4) {
                    auto load = [&](int c) {
                        return vreinterpretq_f32_u8(vld1q_u8(row + x * 4 + c * dc));
                    };
                    auto best = load(0);
                    auto index = vdupq_n_u32(0);
                    for (int c = 1; c < a.channels; c++) {
                        auto v = load(c);
                        index = vbslq_u32(vcgtq_f32(v, best), vdupq_n_u32(c), index);
                        best = vmaxq_f32(v, best);
                    }
                    if (op == Decode::Mask)
                        index = vceqq_u32(index, vdupq_n_u32(cls));
                    auto b = vmovn_u16(vcombine_u16(vmovn_u32(index), vdup_n_u16(0)));
                    auto word = vget_lane_u32(vreinterpret_u32_u8(b), 0);
                    std::memcpy(out + x, &word, 4);
                }
            }
        }
#endif
        for (; x < width; x++) {
            auto p = row + x * dx;
            float best = at(p, 0);
            int id = 0;
            for (int c = 1; c < a.channels; c++) {
                float v = at(p, c);
                if (v > best) {
                    best = v;
                    id = c;
                }
            }
            out[x] = op == Decode::Labels ? id : 255 * (id == cls);
        }
    }
}
void dispatch(TensorView a, ImageView d, Decode op, u8 cls, int begin, int end) {
    switch (a.type) {
    case ScalarType::U8:
        return decodeRows<ScalarType::U8>(a, d, op, cls, begin, end);
    case ScalarType::S8:
        return decodeRows<ScalarType::S8>(a, d, op, cls, begin, end);
    case ScalarType::F16:
        return decodeRows<ScalarType::F16>(a, d, op, cls, begin, end);
    case ScalarType::F32:
        return decodeRows<ScalarType::F32>(a, d, op, cls, begin, end);
    }
}
Status decode(TensorView a, ImageView d, Decode op, u8 cls, float cutoff, Workspace& ws) {
    std::size_t extent;
    if ((op == Decode::Threshold && (a.channels != 1 || !std::isfinite(cutoff))) ||
        !normalizeTensor(a, extent) || !valid(d, 1) || a.width != d.width || a.height != d.height ||
        cls >= a.channels)
        return invalid;
    auto dstEnd = std::uintptr_t(d.data) + d.stride * (d.height - 1) + d.width;
    if (std::uintptr_t(a.data) < dstEnd && std::uintptr_t(d.data) < std::uintptr_t(a.data) + extent)
        return invalid;
    auto p = Access::pool(ws);
    auto s = check(p, a.width, a.height);
    if (s != ok)
        return s;
    if (op == Decode::Threshold) {
        auto plan = thresholdPlan(a, cutoff);
        p->stripes(a.height, [&](int begin, int end, u8*) {
            for (int y = begin; y < end; ++y)
                thresholdRow<false>(a, y, plan, d.data + y * d.stride);
        });
        return ok;
    }
    p->stripes(a.height, [&](int begin, int end, u8*) { dispatch(a, d, op, cls, begin, end); });
    return ok;
}
void axisMap(std::vector<Axis>& map, int src, int dst, Interpolation mode, bool vertical) {
    map.resize(dst);
    const double scale = 1.0 / (double(dst) / src);
    for (int i = 0; i < dst; i++) {
        if (mode == Interpolation::Nearest) {
            int j = int(std::int64_t(i) * src / dst);
            map[i] = {j, j, 0, 0};
            continue;
        }
        // INTER_LINEAR forms single-precision half-pixel positions and
        // rounds both coefficients independently to nearest-even Q11.
        float pos = float((i + 0.5) * scale - 0.5);
        int j = int(std::floor(pos));
        float frac = pos - j;
        // On y, weights stay fractional even when both row indices clamp
        // to the same border row. Dropping them changes the low bits.
        if (!vertical && (j < 0 || j >= src - 1))
            frac = 0;
        map[i] = {std::clamp(j, 0, src - 1), std::clamp(j + 1, 0, src - 1),
                  int(std::lrintf((1.f - frac) * 2048)), int(std::lrintf(frac * 2048))};
    }
}
using Sample = std::uint16_t;
#if HC_NEON
// Pack both taps and both independently rounded coefficients. Keep the
// 16-pixel input load inside the view even at the rightmost output group.
void packLinear(Extras& cache, int width) {
    auto& blocks = cache.linearBlocks;
    blocks.clear();
    const auto& map = cache.xmap;
    if (width < 16 || std::size_t(width) > 2 * map.size())
        return;
    for (std::size_t x = 0; x + 8 <= map.size(); x += 8) {
        int base = std::min(map[x].i, width - 16);
        if (map[x + 7].j - base >= 16)
            break;
        auto& block = blocks.emplace_back();
        block.base = base;
        for (int k = 0; k < 8; ++k) {
            auto v = map[x + k];
            block.indices[k] = v.i - base;
            block.indices[k + 8] = v.j - base;
            block.left[k] = v.left;
            block.right[k] = v.right;
        }
    }
}
template <int channels>
int horizontalBlocks(const u8* src, Sample* dst, const std::vector<LinearBlock>& blocks) {
    int x = 0;
    for (const auto& block : blocks) {
        auto ids = vld1q_u8(block.indices);
        auto left = vld1q_u16(block.left), right = vld1q_u16(block.right);
        auto line = [&](uint8x16_t inputs) {
            auto taps = vqtbl1q_u8(inputs, ids);
            auto a = vmovl_u8(vget_low_u8(taps)), b = vmovl_high_u8(taps);
            auto lo = vmlal_u16(vmull_u16(vget_low_u16(a), vget_low_u16(left)), vget_low_u16(b),
                                vget_low_u16(right));
            auto hi = vmlal_high_u16(vmull_high_u16(a, left), b, right);
            return vshrn_high_n_u32(vshrn_n_u32(lo, 4), hi, 4);
        };
        if constexpr (channels == 1)
            vst1q_u16(dst + x, line(vld1q_u8(src + block.base)));
        else {
            auto rgb = vld3q_u8(src + 3 * block.base);
            uint16x8x3_t out = {{line(rgb.val[0]), line(rgb.val[1]), line(rgb.val[2])}};
            vst3q_u16(dst + 3 * x, out);
        }
        x += 8;
    }
    return x;
}
#endif
// Q7 horizontal values. The short periods of 2x and 4x single-channel
// enlargement allow all phases of eight source pairs to be emitted at once.
template <int scale> void phases(const u8* src, int width, Sample* dst) {
    constexpr int gain = 128 / (2 * scale);
    std::fill_n(dst, scale / 2, Sample(src[0] * 128));
    dst += scale / 2;
    int x = 0;
#if HC_NEON
    for (; x + 8 < width; x += 8) {
        auto a = vld1_u8(src + x), b = vld1_u8(src + x + 1);
        auto delta = vshlq_n_u16(vsubl_u8(b, a), scale == 2 ? 5 : 4);
        auto p0 = vaddq_u16(vshll_n_u8(a, 7), delta);
        auto step = vaddq_u16(delta, delta);
        auto p1 = vaddq_u16(p0, step);
        if constexpr (scale == 2) {
            uint16x8x2_t pairs = {{p0, p1}};
            vst2q_u16(dst + scale * x, pairs);
        } else {
            auto p2 = vaddq_u16(p1, step);
            uint16x8x4_t group = {{p0, p1, p2, vaddq_u16(p2, step)}};
            vst4q_u16(dst + scale * x, group);
        }
    }
#endif
    for (; x + 1 < width; x++)
        for (int j = 0; j < scale; j++)
            dst[scale * x + j] = src[x] * 128 + (src[x + 1] - src[x]) * (2 * j + 1) * gain;
    std::fill_n(dst + scale * x, scale / 2, Sample(src[width - 1] * 128));
}
// Each vertical product loses its fractional bits separately. Rounding
// the full bilinear sum once would give different results at half steps.
template <int rows>
void blend(const Sample* top, const Sample* bottom, u8* dst, std::size_t stride, int size,
           const Axis* weights) {
    int x = 0;
#if HC_NEON
    // Q7 samples and Q11 weights fit signed shorts. Each group shares
    // both source loads across as many as four destination rows.
    int16x8_t left[rows], right[rows];
    for (int k = 0; k < rows; ++k) {
        left[k] = vdupq_n_s16(weights[k].left);
        right[k] = vdupq_n_s16(weights[k].right);
    }
    for (; x + 8 <= size; x += 8) {
        auto upper = vreinterpretq_s16_u16(vld1q_u16(top + x));
        auto lower = vreinterpretq_s16_u16(vld1q_u16(bottom + x));
        for (int k = 0; k < rows; ++k) {
            auto a = vqdmulhq_s16(upper, left[k]);
            auto b = vqdmulhq_s16(lower, right[k]);
            auto sum = vsraq_n_s16(vshrq_n_s16(a, 1), b, 1);
            vst1_u8(dst + k * stride + x, vrshrn_n_u16(vreinterpretq_u16_s16(sum), 2));
        }
    }
#endif
    for (; x < size; ++x)
        for (int k = 0; k < rows; ++k) {
            int a = top[x] * weights[k].left >> 16;
            int b = bottom[x] * weights[k].right >> 16;
            dst[k * stride + x] = (a + b + 2) >> 2;
        }
}
#if HC_NEON
// For 2x/4x in both dimensions a whole phase group shares two rows.
// A Q7 sample is a multiple of 128/(2*scale). Removing these exact
// zero bits once keeps every product below 16384 even at 4x.
template <int scale> void blendGroup(const Sample* upper, const Sample* lower, ImageView dst, int y) {
    constexpr int den = 2 * scale, remove = scale == 4 ? 4 : 5, shift = scale == 4 ? 4 : 2;
    auto first = dst.data + y * dst.stride;
    int x = 0;
    for (; x + 8 <= dst.width; x += 8) {
        auto top = vshrq_n_u16(vld1q_u16(upper + x), remove);
        auto bottom = vshrq_n_u16(vld1q_u16(lower + x), remove);
        auto emit = [&](int j) {
            int t = 2 * j + 1;
            auto a = vmulq_n_u16(top, den - t), b = vmulq_n_u16(bottom, t);
            auto sum = vsraq_n_u16(vshrq_n_u16(a, shift), b, shift);
            vst1_u8(first + j * dst.stride + x, vrshrn_n_u16(sum, 2));
        };
        emit(0);
        emit(1);
        if constexpr (scale == 4) {
            emit(2);
            emit(3);
        }
    }
    for (; x < dst.width; x++) {
        int top = upper[x] >> remove, bottom = lower[x] >> remove;
        for (int j = 0; j < scale; j++) {
            int t = 2 * j + 1;
            first[j * dst.stride + x] = ((top * (den - t) >> shift) + (bottom * t >> shift) + 2) >> 2;
        }
    }
}
#endif
template <int channels>
void linearRows(ConstImageView src, ImageView dst, Extras& cache, int begin, int end, unsigned id) {
    int size = dst.width * channels;
    auto& lines = cache.geometry[id].linear;
    lines.resize(2 * size);
    Sample *upper = lines.data(), *lower = upper + size;
    int first = -1, second = -1;
    auto horizontal = [&](int row, Sample* out) {
        const auto p = src.data + row * src.stride;
        if constexpr (channels == 1) {
            if (dst.width == 2 * src.width && src.width <= (1 << 22))
                return phases<2>(p, src.width, out);
            if (dst.width == 4 * src.width && src.width <= (1 << 21))
                return phases<4>(p, src.width, out);
        }
        int x = 0;
#if HC_NEON
        x = horizontalBlocks<channels>(p, out, cache.linearBlocks);
#endif
        for (; x < dst.width; x++) {
            auto u = cache.xmap[x];
            for (int c = 0; c < channels; c++)
                out[x * channels + c] =
                    (p[u.i * channels + c] * u.left + p[u.j * channels + c] * u.right) >> 4;
        }
    };
    for (int y = begin; y < end; y++) {
        auto v = cache.ymap[y];
        if (v.i == second) {
            std::swap(first, second);
            std::swap(upper, lower);
        }
        if (first != v.i)
            horizontal(first = v.i, upper);
        if (second != v.j)
            horizontal(second = v.j, lower);
#if HC_NEON
        if constexpr (channels == 1) {
            if (v.right == 256 && y + 4 <= end && dst.width == 4 * src.width &&
                dst.height == 4 * src.height && std::max(src.width, src.height) <= (1 << 21)) {
                blendGroup<4>(upper, lower, dst, y);
                y += 3;
                continue;
            }
            if (v.right == 512 && y + 2 <= end && dst.width == 2 * src.width &&
                dst.height == 2 * src.height && std::max(src.width, src.height) <= (1 << 22)) {
                blendGroup<2>(upper, lower, dst, y);
                ++y;
                continue;
            }
        }
#endif
        auto dest = dst.data + y * dst.stride;
        const Axis* w = cache.ymap.data() + y;
        int rows = 1;
        while (rows < 4 && y + rows < end && w[rows].i == v.i && w[rows].j == v.j)
            ++rows;
        switch (rows) {
        case 4:
            blend<4>(upper, lower, dest, dst.stride, size, w);
            break;
        case 3:
            blend<3>(upper, lower, dest, dst.stride, size, w);
            break;
        case 2:
            blend<2>(upper, lower, dest, dst.stride, size, w);
            break;
        default:
            blend<1>(upper, lower, dest, dst.stride, size, w);
            break;
        }
        y += rows - 1;
    }
}
} // namespace
void detail::thresholdBytes(TensorView a, int y, ThresholdPlan plan, u8* dst) {
    thresholdRow<false>(a, y, plan, dst);
}
void detail::thresholdBits(TensorView a, int y, ThresholdPlan plan, u8* dst) {
    thresholdRow<true>(a, y, plan, dst);
}
void detail::decodeLabelRows(TensorView a, int first, int count, u8* dst) {
    a.data = static_cast<const u8*>(a.data) + first * a.row_stride;
    a.height = count;
    dispatch(a, {dst, a.width, count, std::size_t(a.width)}, Decode::Labels, 0, 0, count);
}
Status argmax(TensorView a, ImageView d, Workspace& w) noexcept {
    return decode(a, d, Decode::Labels, 0, 0, w);
}
Status argmaxToMask(TensorView a, ImageView d, u8 cls, Workspace& w) noexcept {
    return decode(a, d, Decode::Mask, cls, 0, w);
}
Status thresholdToMask(TensorView a, ImageView d, float t, Workspace& w) noexcept {
    return decode(a, d, Decode::Threshold, 0, t, w);
}
Status classToMask(ConstImageView a, ImageView d, u8 cls, Workspace& ws) noexcept {
    if (!pair(a, d, 1, 1))
        return invalid;
    auto p = Access::pool(ws);
    auto s = check(p, a.width, a.height);
    if (s != ok)
        return s;
    p->stripes(a.height, [&](int begin, int end, u8*) {
        for (int y = begin; y < end; y++) {
            auto row = a.data + y * a.stride;
            auto out = d.data + y * d.stride;
            int x = 0;
#if HC_NEON
            for (; x + 16 <= a.width; x += 16)
                vst1q_u8(out + x, vceqq_u8(vld1q_u8(row + x), vdupq_n_u8(cls)));
#endif
            for (; x < a.width; x++)
                out[x] = row[x] == cls ? 255 : 0;
        }
    });
    return ok;
}
Status resize(ConstImageView a, ImageView d, Interpolation mode, Workspace& ws) noexcept try {
    if (!valid(a) || !valid(d, a.channels) || overlaps(a, d) ||
        (mode != Interpolation::Nearest && mode != Interpolation::Linear))
        return invalid;
    auto pool = Access::pool(ws);
    auto s = check(pool, d.width, d.height);
    if (s != ok)
        return s;
    auto& cache = pool->scratch();
    // Invalidate before resizing, so a failed allocation cannot leave a stale key.
    if (cache.sw != a.width || cache.sh != a.height || cache.interpolation != mode ||
        cache.xmap.size() != std::size_t(d.width) || cache.ymap.size() != std::size_t(d.height)) {
        cache.sw = 0;
        axisMap(cache.xmap, a.width, d.width, mode, false);
        axisMap(cache.ymap, a.height, d.height, mode, true);
#if HC_NEON
        if (mode == Interpolation::Linear)
            packLinear(cache, a.width);
#endif
        cache.interpolation = mode;
        cache.sw = a.width;
        cache.sh = a.height;
    }
    int n = a.channels;
    if (mode == Interpolation::Linear) {
        auto parts = std::min(pool->threads, unsigned(d.height));
        return parallelItems(*pool, parts, [&](std::size_t i, unsigned id) {
            int start = d.height * i / parts, end = d.height * (i + 1) / parts;
            if (n == 1)
                linearRows<1>(a, d, cache, start, end, id);
            else
                linearRows<3>(a, d, cache, start, end, id);
        });
    }
    pool->stripes(d.height, [&](int begin, int end, u8*) {
        for (int y = begin; y < end; y++) {
            auto v = cache.ymap[y];
            auto dst = d.data + y * d.stride;
            auto up = a.data + v.i * a.stride;
            if (y > begin && cache.ymap[y - 1].i == v.i) {
                std::memcpy(dst, dst - d.stride, n * d.width);
                continue;
            }
            int x = 0;
#if HC_NEON
            if (n == 1 && (d.width == 2 * a.width || d.width == 4 * a.width)) {
                int r = d.width / a.width;
                for (; x + 16 * r <= d.width; x += 16 * r) {
                    auto z = vld1q_u8(up + x / r);
                    if (r == 2) {
                        uint8x16x2_t v = {{z, z}};
                        vst2q_u8(dst + x, v);
                    } else {
                        uint8x16x4_t v = {{z, z, z, z}};
                        vst4q_u8(dst + x, v);
                    }
                }
            }
#endif
            for (; x < d.width; x++)
                for (int c = 0; c < n; c++)
                    dst[x * n + c] = up[cache.xmap[x].i * n + c];
        }
    });
    return ok;
} catch (...) {
    return Status::AllocationFailed;
}
} // namespace hc_cv
