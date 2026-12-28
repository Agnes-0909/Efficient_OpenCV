#include "internal.h"
namespace hc_cv {
using namespace detail;
namespace {
template <bool grow> void cross(const u8* up, const u8* mid, const u8* down, u8* out, int w) {
    auto op = [](u8 a, u8 b) { return grow ? std::max(a, b) : std::min(a, b); };
    auto pixel = [&](int x) {
        out[x] = op(op(up[x], down[x]),
                    op(mid[x], op(mid[std::max(0, x - 1)], mid[std::min(w - 1, x + 1)])));
    };
    pixel(0);
    int x = 1;
#if HC_NEON
    auto vec = [](uint8x16_t a, uint8x16_t b) { return grow ? vmaxq_u8(a, b) : vminq_u8(a, b); };
    if (w >= 32) {
        auto center = vld1q_u8(mid);
        auto prev = vdupq_n_u8(mid[0]);
        x = 0;
        for (; x + 32 <= w; x += 16) {
            auto next = vld1q_u8(mid + x + 16);
            auto horizontal = vec(vextq_u8(prev, center, 15), vextq_u8(center, next, 1));
            auto vertical = vec(vld1q_u8(up + x), vld1q_u8(down + x));
            vst1q_u8(out + x, vec(center, vec(horizontal, vertical)));
            prev = center;
            center = next;
        }
    }
    for (; x + 16 < w; x += 16) {
        auto vertical = vec(vld1q_u8(up + x), vld1q_u8(down + x));
        auto horizontal = vec(vld1q_u8(mid + x - 1), vld1q_u8(mid + x + 1));
        vst1q_u8(out + x, vec(vec(vertical, horizontal), vld1q_u8(mid + x)));
    }
    if (x + 16 == w) {
        auto right = vextq_u8(vld1q_u8(mid + x), vdupq_n_u8(mid[w - 1]), 1);
        auto vertical = vec(vld1q_u8(up + x), vld1q_u8(down + x));
        auto horizontal = vec(vld1q_u8(mid + x - 1), right);
        vst1q_u8(out + x, vec(vec(vertical, horizontal), vld1q_u8(mid + x)));
        return;
    }
#endif
    for (; x < w; x++)
        pixel(x);
}

using Word = std::uint64_t;
inline Word readWord(const u8* p) {
    Word v;
    std::memcpy(&v, p, 8);
    return v;
}
inline void writeWord(u8* p, Word v) {
    std::memcpy(p, &v, 8);
}
#if HC_NEON
const uint8x8_t weights = {1, 2, 4, 8, 16, 32, 64, 128};
#endif
// Only binary 00/ff input. Shrinking in place is safe because each word is read first.
void pack(const u8* src, u8* out, int width) {
    int x = 0;
#if HC_NEON
    for (; x + 64 <= width; x += 64)
        vst1_u8(out + x / 8, pack64(vld1q_u8(src + x), vld1q_u8(src + x + 16), vld1q_u8(src + x + 32),
                                    vld1q_u8(src + x + 48)));
#endif
    for (; x < width; x += 64) {
        Word v = 0;
        for (int i = 0; i < std::min(64, width - x); i++)
            v |= Word(src[x + i] & 1) << i;
        writeWord(out + x / 8, v);
    }
}
inline void expand(Word v, u8* out, int n) {
    int i = 0;
#if HC_NEON
    if (n == 64) {
        if (!v) {
            std::memset(out, 0, 64);
            return;
        }
        const uint8x16_t mask = vcombine_u8(weights, weights);
        const uint8x16_t idx = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
        auto bytes = vreinterpretq_u8_u64(vdupq_n_u64(v));
        for (int k = 0; k < 4; k++) {
            auto selected = vqtbl1q_u8(bytes, vaddq_u8(idx, vdupq_n_u8(k * 2)));
            vst1q_u8(out + 16 * k, vtstq_u8(mask, selected));
        }
        return;
    }
    for (; i + 8 <= n; i += 8)
        vst1_u8(out + i, vtst_u8(vdup_n_u8(u8(v >> i)), weights));
#endif
    for (; i < n; i++)
        out[i] = u8(0u - ((v >> i) & 1));
}
template <bool grow, bool final = false>
void packedCross(const u8* up, const u8* mid, const u8* down, u8* __restrict out, int w) {
    constexpr Word neutral = grow ? 0 : ~Word(0);
    Word prev = neutral, cur = readWord(mid);
    auto combine = [&](int i, Word next) {
        Word l = (cur << 1) | (prev >> 63);
        Word r = (cur >> 1) | (next << 63);
        Word a = readWord(up + i), b = readWord(down + i);
        return grow ? (a | b | l | cur | r) : (a & b & l & cur & r);
    };
    // All complete interior words have both carries available. Keep border
    // handling and partial-word expansion out of the steady-state loop.
    const int last = ((w - 1) / 64) * 8;
    for (int i = 0; i < last; i += 8) {
        Word next = readWord(mid + i + 8);
        Word result = combine(i, next);
        if constexpr (final)
            expand(result, out + 8 * i, 64);
        else
            writeWord(out + i, result);
        prev = cur;
        cur = next;
    }
    int n = w - 8 * last;
    Word valid = ~Word(0) >> (64 - n);
    cur |= neutral & ~valid;
    Word result = combine(last, neutral);
    if constexpr (final)
        expand(result, out + 8 * last, n);
    else
        writeWord(out + last, result & valid);
}

template <int stages, bool packed, bool fused>
void pipeline(ConstImageView src, NV12View nv, const Table* table, ImageView dst, Morph op, Pool& p) {
    const int w = dst.width, h = dst.height;
    p.stripes(h, [&](int begin, int end, u8* data) {
        // Four input slots allow the NV12 producer to generate two rows together.
        auto input = [&](int y) { return data + (y % 4) * p.pitch; };
        auto cache = [&](int stage, int y) { return data + (4 + 3 * stage + y % 3) * p.pitch; };
        for (int t = begin - stages; t < end + stages; t++) {
            if (t >= 0 && t < h) {
                if constexpr (fused) {
                    if (!(t & 1))
                        maskPair(nv, t, input(t), input(t + 1), *table);
                }
                if constexpr (packed) {
                    const u8* line = fused ? input(t) : src.data + t * src.stride;
                    pack(line, input(t), w);
                }
            }
            // Each stage is one row behind its producer. Only true image edges clamp.
            for (int s = 0; s < stages; s++) {
                int y = t - s - 1, halo = stages - s - 1;
                if (y < 0 || y >= h || y < begin - halo || y >= end + halo)
                    continue;
                auto row = [&](int r) -> const u8* {
                    if (s)
                        return cache(s - 1, r);
                    if constexpr (fused || packed)
                        return input(r);
                    else
                        return src.data + r * src.stride;
                };
                auto up = row(std::max(0, y - 1)), mid = row(y), down = row(std::min(h - 1, y + 1));
                bool last = s == stages - 1;
                auto out = last ? dst.data + y * dst.stride : cache(s, y);
                bool grow = stages == 4   ? s == 0 || s == 3
                            : stages == 2 ? (op == Morph::Close) == (s == 0)
                                          : op == Morph::Dilate;
                if constexpr (packed) {
                    static_assert(stages == 4);
                    if (last)
                        packedCross<true, true>(up, mid, down, out, w);
                    else if (grow)
                        packedCross<true>(up, mid, down, out, w);
                    else
                        packedCross<false>(up, mid, down, out, w);
                } else {
                    if (grow)
                        cross<true>(up, mid, down, out, w);
                    else
                        cross<false>(up, mid, down, out, w);
                }
            }
        }
    });
}
template <bool grow> Status single(ConstImageView a, ImageView d) {
    if (!pair(a, d, 1, 1))
        return invalid;
    for (int y = 0; y < a.height; y++)
        cross<grow>(a.data + std::max(0, y - 1) * a.stride, a.data + y * a.stride,
                    a.data + std::min(a.height - 1, y + 1) * a.stride, d.data + y * d.stride, a.width);
    return ok;
}
} // namespace
namespace {
constexpr int floatRows = 8;
constexpr int bitRows = 16;
} // namespace
void detail::FilterRows::bind(const FilterSource& a, u8* memory) {
    src = &a;
    data = memory;
    stride = ((a.width + 63) / 64) * 8;
    next = firstFloat = -1;
    empty = data + 14 * stride;
    full = data + 15 * stride;
    std::memset(data + 14 * stride, 0, stride);
    std::memset(data + 15 * stride, 255, stride);
}
void detail::FilterRows::init(const FilterSource& a, Pool& pool, unsigned worker) {
    // At equal geometry 16 bit rows and up to eight byte rows always fit
    // the worker's 13 byte rows. Only downscaling may need more space.
    int bytes = a.table ? 2 : (a.scores.data && a.scores.type == ScalarType::F32 ? floatRows : 0);
    std::size_t need = bitRows * ((a.width + 63) / 64) * 8 + bytes * a.width;
    auto room = 13 * pool.pitch;
    if (need <= room)
        return bind(a, pool.rows.data() + worker * room);
    auto& temp = pool.extra->geometry[worker].labelRow;
    temp.resize(need);
    bind(a, temp.data());
}
const u8* detail::FilterRows::read(int y) {
    const auto& a = *src;
    const int w = a.width, h = a.height;
    if (next == y + 5)
        return row[13];
    // Output depends only on y-4 ... y+4. Restart after a large
    // downsampling jump, preserving NV12 pair alignment.
    if (next < 0 || next < y - 4)
        next = std::max(0, y - 4) & ~1;
    auto raw = data + bitRows * stride;
    auto input = [&](int r) { return data + (r % 4) * stride; };
    for (; next <= y + 4; ++next) {
        const int t = next;
        if (t < h) {
            auto buf = input(t);
            row[t % 4] = buf;
            if (a.table) {
                if (!(t & 1)) {
                    maskPair(a.nv, t, raw, raw + w, *a.table);
                    pack(raw, buf, w);
                    pack(raw + w, input(t + 1), w);
                }
            } else if (a.bgr)
                a.bgr->apply<true>(a.mask.data + t * a.mask.stride, buf, w);
            else if (a.mask.data) {
                const auto line = a.mask.data + t * a.mask.stride;
                if (!std::memcmp(line, line + 1, w - 1))
                    row[t % 4] = line[0] ? full : empty;
                else
                    pack(line, buf, w);
            } else if (a.scores.type == ScalarType::F32) {
                // Stream several contiguous float scanlines before packing.
                if (firstFloat < 0 || t >= firstFloat + floatRows) {
                    firstFloat = t;
                    for (int j = 0; j < std::min(floatRows, h - t); ++j)
                        thresholdBytes(a.scores, t + j, a.plan, raw + j * w);
                }
                pack(raw + (t - firstFloat) * w, buf, w);
            } else
                thresholdBits(a.scores, t, a.plan, buf);
        }
        for (int s = 0; s < 4; ++s) {
            const int r = t - 1 - s;
            if (r < 0 || r >= h || r < y - 3 + s)
                continue;
            auto get = [&](int k) { return row[s ? 4 + 3 * (s - 1) + k % 3 : k % 4]; };
            auto u = get(std::max(0, r - 1)), m = get(r), d = get(std::min(h - 1, r + 1));
            int slot = s == 3 ? 13 : 4 + 3 * s + r % 3;
            bool grow = s == 0 || s == 3;
            // OR absorbs a full row, AND absorbs an empty row. Uniform
            // neighbors propagate by pointer without touching their words.
            auto absorbing = grow ? full : empty;
            if (u == absorbing || m == absorbing || d == absorbing)
                row[slot] = absorbing;
            else if (u == m && d == m && (m == empty || m == full))
                row[slot] = m;
            else {
                auto out = data + slot * stride;
                if (grow)
                    packedCross<true>(u, m, d, out, w);
                else
                    packedCross<false>(u, m, d, out, w);
                row[slot] = out;
            }
        }
    }
    return row[13];
}
Status erode3x3(ConstImageView a, ImageView d) noexcept {
    return single<false>(a, d);
}
Status dilate3x3(ConstImageView a, ImageView d) noexcept {
    return single<true>(a, d);
}
Status morphologyEx(ConstImageView a, ImageView d, Morph op, Workspace& ws) noexcept {
    if (!pair(a, d, 1, 1))
        return invalid;
    auto p = Access::pool(ws);
    auto status = check(p, a.width, a.height);
    if (status != ok)
        return status;
    switch (op) {
    case Morph::Erode:
    case Morph::Dilate:
        pipeline<1, false, false>(a, {}, nullptr, d, op, *p);
        break;
    case Morph::Open:
    case Morph::Close:
        pipeline<2, false, false>(a, {}, nullptr, d, op, *p);
        break;
    case Morph::CloseOpen:
        pipeline<4, false, false>(a, {}, nullptr, d, op, *p);
        break;
    default:
        return invalid;
    }
    return ok;
}
Status closeOpen3x3(ConstImageView a, ImageView d, Workspace& ws) noexcept {
    return morphologyEx(a, d, Morph::CloseOpen, ws);
}
Status binaryCloseOpen3x3(ConstImageView a, ImageView d, Workspace& ws) noexcept {
    if (!pair(a, d, 1, 1))
        return invalid;
    auto p = Access::pool(ws);
    auto status = check(p, a.width, a.height);
    if (status != ok)
        return status;
    pipeline<4, true, false>(a, {}, nullptr, d, Morph::CloseOpen, *p);
    return ok;
}
Status nv12ToMaskCloseOpen3x3(NV12View a, ImageView d, const ColorLUT& lut, Workspace& ws) noexcept {
    if (!pair(a, d, 1))
        return invalid;
    auto t = Access::table(lut);
    if (!t)
        return Status::NotReady;
    auto p = Access::pool(ws);
    auto status = check(p, a.width, a.height);
    if (status != ok)
        return status;
    pipeline<4, true, true>({}, a, t, d, Morph::CloseOpen, *p);
    return ok;
}
} // namespace hc_cv
