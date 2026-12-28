#pragma once
#include "hc_cv.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__aarch64__) && !defined(HC_CV_SCALAR)
#include <arm_neon.h>
#define HC_NEON 1
#else
#define HC_NEON 0
#endif

namespace hc_cv::detail {
constexpr auto ok = Status::Ok;
constexpr auto invalid = Status::InvalidArgument;
inline bool dimensions(int w, int h) {
    return w > 0 && h > 0 && w <= (1 << 24) && h <= (1 << 24);
}
inline bool span(const u8* p, int h, std::size_t stride, std::size_t row) {
    const auto max = std::numeric_limits<std::ptrdiff_t>::max();
    return p && stride >= row && stride <= std::size_t(max) / h &&
           std::uintptr_t(p) <= UINTPTR_MAX - (stride * (h - 1) + row);
}
inline bool valid(ConstImageView a, int c = 0) {
    return dimensions(a.width, a.height) && (a.channels == 1 || a.channels == 3) &&
           (!c || a.channels == c) && span(a.data, a.height, a.stride, a.width * a.channels);
}
inline bool overlaps(ConstImageView a, ConstImageView b) {
    auto end = [](ConstImageView v) {
        return std::uintptr_t(v.data) + (v.height - 1) * v.stride + v.width * v.channels;
    };
    return std::uintptr_t(a.data) < end(b) && std::uintptr_t(b.data) < end(a);
}
inline bool pair(ConstImageView a, ImageView b, int in, int out) {
    return valid(a, in) && valid(b, out) && a.width == b.width && a.height == b.height &&
           !overlaps(a, b);
}
inline bool pair(NV12View a, ImageView b, int out) {
    ConstImageView y{a.y, a.width, a.height, a.y_stride};
    ConstImageView uv{a.uv, a.width, a.height / 2, a.uv_stride};
    return !(a.width & 1) && !(a.height & 1) && pair(y, b, 1, out) && valid(uv, 1) && !overlaps(uv, b);
}
inline bool valid(Rules r) {
    return r.include && r.include_count && (!r.exclude_count || r.exclude);
}
inline bool matches(const u8* p, int channels, Rules r) {
    auto any = [&](const Range* ranges, std::size_t n) {
        for (std::size_t i = 0; i < n; i++) {
            const Range& t = ranges[i];
            bool hit = true;
            for (int c = 0; c < channels; c++)
                hit &= t.low[c] <= p[c] && p[c] <= t.high[c];
            if (hit)
                return true;
        }
        return false;
    };
    return any(r.include, r.include_count) && !any(r.exclude, r.exclude_count);
}

// Each horizontal interval has a downward link at its left endpoint and
// an upward link at its right endpoint. Run 0 is reserved for an empty link.
struct Run {
    int left, right, y, down, up;
};
struct Axis {
    int i, j, left, right;
};
// Two 8-lane gathers from a bounded 16-pixel window.
struct LinearBlock {
    int base;
    u8 indices[16];
    std::uint16_t left[8], right[8];
};
struct Segment {
    std::size_t first, last;
};
struct FillEdge {
    std::int64_t x, dx;
    int start, end;
    std::size_t next;
};
struct GeometryScratch {
    std::vector<Segment> stack;
    std::vector<Point> hull, sorted;
    std::vector<std::int64_t> intersections;
    std::vector<std::size_t> active;
    std::vector<std::uint16_t> linear;
    std::vector<u8> labelRow; // when downsampling a tensor wider than the pool pitch
};
struct ClassRuns {
    std::vector<Run> runs;
    std::vector<Polygon> rings;
    std::vector<Point> points;
    std::vector<int> remap;
};
struct ComponentRun {
    int x, end, y, id;
};
struct Extras {
    std::vector<FillEdge> edges;
    std::vector<std::size_t> heads;
    std::vector<Axis> xmap, ymap;
    std::vector<LinearBlock> linearBlocks;
    int sw = 0, sh = 0;
    Interpolation interpolation{};
    std::array<ClassRuns, 256> classes;
    std::vector<std::array<std::vector<Run>, 256>> stripes;
    std::vector<GeometryScratch> geometry;
    std::vector<ComponentRun> components;
    std::vector<int> parents;
    std::size_t bytes() const;
};
struct Pool {
    int width, height;
    unsigned threads;
    std::size_t pitch;
    std::vector<u8> rows;
    std::vector<Run> runs;
    std::unique_ptr<Extras> extra;
    Extras& scratch() {
        if (!extra)
            extra = std::make_unique<Extras>();
        if (extra->geometry.size() != threads)
            extra->geometry.resize(threads);
        return *extra;
    }
    std::vector<std::thread> workers;
    std::mutex lock;
    std::condition_variable wake, done;
    unsigned generation = 0, remaining = 0;
    bool stopping = false;
    void (*fn)(void*, unsigned) = nullptr;
    void* context = nullptr;

    ~Pool();
    void worker(unsigned index);
    template <class F> void run(F task) {
        if (threads == 1) {
            task(0);
            return;
        }
        {
            std::lock_guard<std::mutex> g(lock);
            context = &task;
            fn = [](void* arg, unsigned id) { (*static_cast<F*>(arg))(id); };
            remaining = threads - 1;
            ++generation;
        }
        wake.notify_all();
        task(0);
        std::unique_lock<std::mutex> g(lock);
        done.wait(g, [&] { return !remaining; });
    }
    // Split in units of two luma rows. Some workers may have no work.
    template <class F> void stripes(int h, F task) {
        run([&](unsigned id) {
            auto cut = [&](unsigned i) { return std::min(h, int(((h + 1) / 2) * i / threads) * 2); };
            int begin = cut(id), end = cut(id + 1);
            if (begin < end)
                task(begin, end, rows.data() + id * 13 * pitch);
        });
    }
};
// Workers must never propagate allocation failures across a thread boundary.
template <class F> Status parallelItems(Pool& pool, std::size_t count, F work) {
    std::atomic<std::size_t> next{0};
    std::atomic<Status> result{ok};
    auto task = [&](unsigned id) {
        try {
            while (result.load(std::memory_order_relaxed) == ok) {
                auto i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count)
                    break;
                work(i, id);
            }
        } catch (...) {
            result.store(Status::AllocationFailed);
        }
    };
    if (count < 2)
        task(0);
    else
        pool.run(task);
    return result.load();
}
bool normalizeTensor(TensorView&, std::size_t& extent);
struct ThresholdPlan {
    float cutoff;
    int first; // first passing code, in monotone byte or half order
};
ThresholdPlan thresholdPlan(TensorView, float cutoff);
void thresholdBytes(TensorView, int y, ThresholdPlan, u8* out);
void thresholdBits(TensorView, int y, ThresholdPlan, u8* out);
#if HC_NEON
inline uint8x8_t pack64(uint8x16_t a, uint8x16_t b, uint8x16_t c, uint8x16_t d) {
    const uint8x16_t mask = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    auto x = vpaddq_u8(vandq_u8(a, mask), vandq_u8(b, mask));
    auto y = vpaddq_u8(vandq_u8(c, mask), vandq_u8(d, mask));
    auto pairs = vpaddq_u8(x, y);
    return vpadd_u8(vget_low_u8(pairs), vget_high_u8(pairs));
}
#endif
void decodeLabelRows(TensorView, int first, int count, u8* dst);
void simplify(Ring, PointBuffer&, double, bool, GeometryScratch&);
// Enumerate maximal horizontal intervals. Binary mode merges all nonzero values.
template <bool binary, class F> void intervals(const u8* row, int width, F emit) {
    auto value = [&](int i) { return binary ? u8(row[i] != 0) : row[i]; };
    int begin = 0, x = 1;
    auto split = [&](int i) {
        emit(begin, i, value(begin));
        begin = i;
    };
#if HC_NEON
    // Read each chunk once and carry its last pixel to the next comparison.
    auto prev = vdupq_n_u8(row[0]);
    x = 0;
    for (; x + 16 <= width; x += 16) {
        auto r = vld1q_u8(row + x), l = vextq_u8(prev, r, 15);
        prev = r;
        auto edge = binary ? veorq_u8(vceqzq_u8(l), vceqzq_u8(r)) : vmvnq_u8(vceqq_u8(l, r));
        auto bits = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(edge), 4)), 0) &
                    UINT64_C(0x1111111111111111);
        while (bits) {
            split(x + __builtin_ctzll(bits) / 4);
            bits &= bits - 1;
        }
    }
#endif
    if (!x)
        x = 1;
    for (; x < width; x++)
        if (value(x) != value(x - 1))
            split(x);
    split(width);
}
using Bits = std::array<u8, 32>;
struct Table {
    std::vector<Bits> bits;
    std::vector<std::uint16_t> index;
    u8 lower[64], upper[64];
    bool prefilter;
};
struct BgrPlan {
    Rules rules;
    u8 axes[3][256]{};
    unsigned include = 0;
    bool compact, green = true;
    int minV = 255, maxV = 0, minS = 255;
    explicit BgrPlan(Rules);
    template <bool packed> void apply(const u8*, u8*, int) const;
};
// Immutable configuration and a per-worker streaming cross filter.
struct FilterSource {
    int width, height;
    ConstImageView mask{};
    NV12View nv{};
    const Table* table = nullptr;
    TensorView scores{};
    ThresholdPlan plan{};
    const BgrPlan* bgr = nullptr;
};
struct FilterRows {
    const FilterSource* src = nullptr;
    u8* data = nullptr;
    int stride = 0, next = -1, firstFloat = -1;
    const u8* row[14]{};
    const u8* empty = nullptr;
    const u8* full = nullptr;
    void bind(const FilterSource&, u8*);
    void init(const FilterSource&, Pool&, unsigned);
    const u8* read(int y);
};
struct Access {
    static Pool* pool(Workspace& w) { return static_cast<Pool*>(w.impl_); }
    static const Table* table(const ColorLUT& t) { return static_cast<Table*>(t.impl_); }
};
inline Status check(Pool* p, int w, int h) {
    if (!p)
        return Status::NotReady;
    return w <= p->width && h <= p->height ? ok : Status::InsufficientCapacity;
}
void maskPair(NV12View, int row, u8* d0, u8* d1, const Table&);
} // namespace hc_cv::detail
