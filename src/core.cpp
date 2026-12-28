#include "internal.h"
namespace hc_cv {
using namespace detail;
const char* statusString(Status s) noexcept {
    switch (s) {
    case Status::Ok:
        return "ok";
    case Status::InvalidArgument:
        return "invalid argument or overlapping images";
    case Status::NotReady:
        return "prepare workspace or build color table first";
    case Status::InsufficientCapacity:
        return "insufficient capacity";
    case Status::AllocationFailed:
        return "allocation failed";
    case Status::ThreadError:
        return "worker creation failed";
    }
    return "unknown status";
}
Pool::~Pool() {
    {
        std::lock_guard<std::mutex> g(lock);
        stopping = true;
    }
    wake.notify_all();
    for (auto& t : workers)
        t.join();
}
void Pool::worker(unsigned index) {
    unsigned seen = 0;
    std::unique_lock<std::mutex> g(lock);
    for (;;) {
        wake.wait(g, [&] { return stopping || seen != generation; });
        if (stopping)
            return;
        seen = generation;
        g.unlock();
        fn(context, index);
        g.lock();
        if (--remaining == 0)
            done.notify_one();
    }
}
Workspace::~Workspace() {
    delete Access::pool(*this);
}
Status Workspace::prepare(int w, int h, unsigned n, bool contours) noexcept {
    if (!dimensions(w, h) || !n || n > 64)
        return invalid;
    try {
        auto p = std::make_unique<Pool>();
        p->width = w;
        p->height = h;
        p->threads = n;
        p->pitch = (w + 63) & ~std::size_t(63);
        p->rows.resize(13 * n * p->pitch);
        if (contours)
            p->runs.resize(std::max<std::size_t>(128, (std::size_t(w + 2) * (h + 2) + sizeof(Run) - 1) /
                                                          sizeof(Run)));
        for (unsigned i = 1; i < n; i++)
            p->workers.emplace_back(&Pool::worker, p.get(), i);
        delete Access::pool(*this);
        impl_ = p.release();
        return ok;
    } catch (const std::system_error&) {
        return Status::ThreadError;
    } catch (...) {
        return Status::AllocationFailed;
    }
}
std::size_t Extras::bytes() const {
    auto bytes = [](const auto& v) { return v.capacity() * sizeof(v[0]); };
    auto n = sizeof(*this) + bytes(xmap) + bytes(ymap) + bytes(geometry) + bytes(components) +
             bytes(parents) + bytes(edges) + bytes(heads) + bytes(linearBlocks);
    for (auto& g : geometry)
        n += bytes(g.stack) + bytes(g.hull) + bytes(g.sorted) + bytes(g.intersections) +
             bytes(g.active) + bytes(g.linear) + bytes(g.labelRow);
    for (auto& c : classes)
        n += bytes(c.runs) + bytes(c.rings) + bytes(c.points) + bytes(c.remap);
    n += bytes(stripes);
    for (auto& stripe : stripes)
        for (auto& runs : stripe)
            n += bytes(runs);
    return n;
}
std::size_t Workspace::scratchBytes() const noexcept {
    auto p = static_cast<const Pool*>(impl_);
    return p ? p->rows.capacity() + p->runs.capacity() * sizeof(Run) +
                   (p->extra ? p->extra->bytes() : 0)
             : 0;
}

namespace {
enum class Op { And, Or, Not, Threshold };
template <Op op>
Status transform(ConstImageView a, ConstImageView b, ImageView d, u8 cutoff = 0, u8 maximum = 0,
                 bool inverse = false) {
    constexpr bool two = op == Op::And || op == Op::Or;
    if (!pair(a, d, 0, a.channels) || (two && !pair(b, d, a.channels, a.channels)))
        return invalid;
    int len = a.width * a.channels;
    for (int y = 0; y < a.height; y++) {
        auto src = a.data + y * a.stride;
        auto rhs = two ? b.data + y * b.stride : nullptr;
        auto dst = d.data + y * d.stride;
        int x = 0;
#if HC_NEON
        for (; x + 16 <= len; x += 16) {
            auto v = vld1q_u8(src + x);
            if constexpr (op == Op::And)
                v = vandq_u8(v, vld1q_u8(rhs + x));
            if constexpr (op == Op::Or)
                v = vorrq_u8(v, vld1q_u8(rhs + x));
            if constexpr (op == Op::Not)
                v = vmvnq_u8(v);
            if constexpr (op == Op::Threshold) {
                v = vcgtq_u8(v, vdupq_n_u8(cutoff));
                v = vandq_u8(inverse ? vmvnq_u8(v) : v, vdupq_n_u8(maximum));
            }
            vst1q_u8(dst + x, v);
        }
#endif
        for (; x < len; x++) {
            if constexpr (op == Op::And)
                dst[x] = src[x] & rhs[x];
            if constexpr (op == Op::Or)
                dst[x] = src[x] | rhs[x];
            if constexpr (op == Op::Not)
                dst[x] = ~src[x];
            if constexpr (op == Op::Threshold)
                dst[x] = ((src[x] > cutoff) != inverse) ? maximum : 0;
        }
    }
    return ok;
}
#if HC_NEON
// Preload up to four three-channel intervals. For lo <= hi, modular
// subtraction maps [lo,hi] exactly onto [0,hi-lo], even when lo is zero.
template <int N> void fixedRanges(ConstImageView a, ImageView d, Rules r) {
    uint8x16_t lo[N][3], span[N][3];
    for (int i = 0; i < N; ++i)
        for (int c = 0; c < 3; c++) {
            const auto& box = r.include[i];
            lo[i][c] = vdupq_n_u8(box.low[c]);
            span[i][c] = vdupq_n_u8(box.high[c] - box.low[c]);
        }
    for (int y = 0; y < a.height; y++) {
        auto src = a.data + y * a.stride;
        auto dst = d.data + y * d.stride;
        int x = 0;
        for (; x + 16 <= a.width; x += 16) {
            auto p = vld3q_u8(src + 3 * x);
            auto any = vdupq_n_u8(0);
            for (int i = 0; i < N; ++i) {
                auto all = vdupq_n_u8(255);
                for (int c = 0; c < 3; c++)
                    all = vandq_u8(all, vcleq_u8(vsubq_u8(p.val[c], lo[i][c]), span[i][c]));
                any = vorrq_u8(any, all);
            }
            vst1q_u8(dst + x, any);
        }
        for (; x < a.width; x++)
            dst[x] = matches(src + 3 * x, 3, r) ? 255 : 0;
    }
}
bool simpleRanges(Rules r) {
    if (r.include_count > 4 || r.exclude_count > 8)
        return false;
    for (std::size_t i = 0; i < r.include_count; i++) {
        const auto& a = r.include[i];
        for (int c = 0; c < 3; c++)
            if (a.high[c] < a.low[c])
                return false;
        for (std::size_t j = 0; j < r.exclude_count; j++) {
            const auto& b = r.exclude[j];
            bool intersects = true;
            for (int c = 0; c < 3; c++)
                intersects &= a.low[c] <= b.high[c] && b.low[c] <= a.high[c];
            if (intersects)
                return false;
        }
    }
    return true;
}
#endif
template <int channels> void rangeRows(ConstImageView a, ImageView d, Rules r) {
#if HC_NEON
    // Disjoint exclusions cannot remove any selected pixel. Overlapping
    // rules and inverted intervals use the general implementation below.
    if constexpr (channels == 3) {
        if (simpleRanges(r)) {
            switch (r.include_count) {
            case 1:
                return fixedRanges<1>(a, d, r);
            case 2:
                return fixedRanges<2>(a, d, r);
            case 3:
                return fixedRanges<3>(a, d, r);
            case 4:
                return fixedRanges<4>(a, d, r);
            }
        }
    }
#endif
    for (int y = 0; y < a.height; y++) {
        auto src = a.data + y * a.stride;
        auto dst = d.data + y * d.stride;
        int x = 0;
#if HC_NEON
        for (; x + 16 <= a.width; x += 16) {
            uint8x16x3_t p{};
            if constexpr (channels == 3)
                p = vld3q_u8(src + 3 * x);
            else
                p.val[0] = vld1q_u8(src + x);
            auto any = [&](const Range* list, std::size_t n) {
                auto hit = vdupq_n_u8(0);
                for (std::size_t i = 0; i < n; i++) {
                    auto all = vdupq_n_u8(255);
                    for (int c = 0; c < channels; c++) {
                        auto lo = vdupq_n_u8(list[i].low[c]), hi = vdupq_n_u8(list[i].high[c]);
                        all = vandq_u8(all, vandq_u8(vcgeq_u8(p.val[c], lo), vcleq_u8(p.val[c], hi)));
                    }
                    hit = vorrq_u8(hit, all);
                }
                return hit;
            };
            auto keep = any(r.include, r.include_count);
            if (r.exclude_count && vmaxvq_u8(keep))
                keep = vbicq_u8(keep, any(r.exclude, r.exclude_count));
            vst1q_u8(dst + x, keep);
        }
#endif
        for (; x < a.width; x++)
            dst[x] = matches(src + x * channels, channels, r) ? 255 : 0;
    }
}
} // namespace
Status threshold(ConstImageView a, ImageView d, u8 cut, u8 maxval, bool inv) noexcept {
    return transform<Op::Threshold>(a, {}, d, cut, maxval, inv);
}
Status bitwise_and(ConstImageView a, ConstImageView b, ImageView d) noexcept {
    return transform<Op::And>(a, b, d);
}
Status bitwise_or(ConstImageView a, ConstImageView b, ImageView d) noexcept {
    return transform<Op::Or>(a, b, d);
}
Status bitwise_not(ConstImageView a, ImageView d) noexcept {
    return transform<Op::Not>(a, {}, d);
}
Status inRange(ConstImageView a, ImageView d, Range t) noexcept {
    return inRangeMulti(a, d, {&t, 1});
}
Status inRangeMulti(ConstImageView a, ImageView d, Rules r) noexcept {
    if (!valid(r) || !pair(a, d, 0, 1))
        return invalid;
    if (a.channels == 1)
        rangeRows<1>(a, d, r);
    else
        rangeRows<3>(a, d, r);
    return ok;
}
Status countNonZero(ConstImageView a, std::size_t& n) noexcept {
    if (!valid(a, 1))
        return invalid;
    n = 0;
    for (int y = 0; y < a.height; y++) {
        auto s = a.data + y * a.stride;
        int x = 0;
#if HC_NEON
        // Each lane sees at most 255 comparisons before the widened sum.
        for (; x + 16 <= a.width;) {
            int end = std::min(x + 255 * 16, a.width);
            auto zero = vdupq_n_u8(0);
            int begin = x;
            for (; x + 16 <= end; x += 16)
                zero = vsubq_u8(zero, vceqzq_u8(vld1q_u8(s + x)));
            n += std::size_t(x - begin) - vaddlvq_u8(zero);
        }
#endif
        for (; x < a.width; x++)
            n += s[x] != 0;
    }
    return ok;
}
} // namespace hc_cv
