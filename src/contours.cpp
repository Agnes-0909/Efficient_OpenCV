#include "internal.h"
#include <type_traits>
namespace hc_cv {
using namespace detail;
Status boundingRect(const Point* points, std::size_t n, Rect& box) noexcept {
    if (!n) {
        box = {};
        return ok;
    }
    if (!points)
        return invalid;
    int l = points->x, r = l, t = points->y, b = t;
    for (std::size_t i = 1; i < n; i++) {
        l = std::min(l, points[i].x);
        r = std::max(r, points[i].x);
        t = std::min(t, points[i].y);
        b = std::max(b, points[i].y);
    }
    if (std::int64_t(r) - l >= INT32_MAX || std::int64_t(b) - t >= INT32_MAX)
        return invalid;
    box = {l, t, r - l + 1, b - t + 1};
    return ok;
}
Status boundingRect(ConstImageView a, Rect& box) noexcept {
    if (!valid(a, 1))
        return invalid;
    auto row = [&](int y) { return a.data + y * a.stride; };
    // Search only outside the known horizontal bounds. Once the top and
    // bottom foreground rows are known, interior pixels cannot change them.
    auto first = [](const u8* p, int end) {
        int x = 0;
#if HC_NEON
        for (; x + 64 <= end; x += 64) {
            auto v = vld1q_u8_x4(p + x);
            auto any = vorrq_u8(vorrq_u8(v.val[0], v.val[1]), vorrq_u8(v.val[2], v.val[3]));
            if (vmaxvq_u8(any))
                break;
        }
        while (x + 16 <= end && !vmaxvq_u8(vld1q_u8(p + x)))
            x += 16;
#endif
        while (x < end && !p[x])
            ++x;
        return x;
    };
    auto last = [&](const u8* p, int lower) {
        int x = a.width;
#if HC_NEON
        for (; x - 64 >= lower; x -= 64) {
            auto v = vld1q_u8_x4(p + x - 64);
            auto any = vorrq_u8(vorrq_u8(v.val[0], v.val[1]), vorrq_u8(v.val[2], v.val[3]));
            if (vmaxvq_u8(any))
                break;
        }
        while (x - 16 >= lower && !vmaxvq_u8(vld1q_u8(p + x - 16)))
            x -= 16;
#endif
        while (x > lower && !p[x - 1])
            --x;
        return x;
    };
    int t = 0, b = a.height - 1, l = a.width;
    while (t < a.height && (l = first(row(t), a.width)) == a.width)
        ++t;
    if (t == a.height) {
        box = {};
        return ok;
    }
    int end = last(row(t), l + 1);
    while (b > t && first(row(b), a.width) == a.width)
        --b;
    for (int y = b; y > t && (l || end != a.width); --y) {
        if (l)
            l = first(row(y), l);
        if (end != a.width)
            end = last(row(y), end);
    }
    box = {l, t, end - l, b - t + 1};
    return ok;
}

namespace {
Status finish(ContourBuffer& out) {
    if (out.size > out.capacity || (out.points && out.point_size > out.point_capacity))
        return Status::InsufficientCapacity;
    if (out.size > 1)
        std::reverse(out.contours, out.contours + out.size);
    return ok;
}
// Traverse the bottom of an upper run left-to-right and the top of a lower
// run right-to-left. The first contact joins their left boundaries and the
// last contact joins their right boundaries. Further contacts on the same
// side create a detour back to the adjacent run in this row (negative link).
void linkRows(Run* runs, int prev, int prevEnd, int row, int end) {
    int i = prev, j = row;
    while (i < prevEnd && j < end) {
        auto& a = runs[i];
        auto& b = runs[j];
        if (a.right + 1 < b.left) {
            ++i;
            continue;
        }
        if (b.right + 1 < a.left) {
            ++j;
            continue;
        }
        if (!a.down)
            a.down = b.up ? -j : j;
        else
            runs[j - 1].up = -i;
        b.up = i;
        if (a.right < b.right)
            ++i;
        else if (a.right > b.right)
            ++j;
        else {
            ++i;
            ++j;
        }
    }
}
constexpr int visited = INT32_MIN;
template <bool savePoints, bool structured = false>
void walk(Run* runs, int start, ContourBuffer& out, ClassRuns* graph = nullptr, bool hole = false,
          int parent = -1, bool hierarchy = false) {
    const auto offset = out.point_size;
    int x = hole ? runs[start].right : runs[start].left, y = runs[start].y;
    int top = y, bottom = y, left = x, right = x, dir = 0;
    std::int64_t area = 0;
    int initialDir = 0;
    auto vertex = [&] {
        if constexpr (structured) {
            graph->points.push_back({x, y});
            top = std::min(top, y);
            bottom = std::max(bottom, y);
            left = std::min(left, x);
            right = std::max(right, x);
        } else if constexpr (savePoints) {
            if (out.point_size < out.point_capacity)
                out.points[out.point_size] = {x, y};
        }
        ++out.point_size;
    };
    // Keep the state in registers across the steps of each run crossing.
    auto step = [&](int nx, int ny) __attribute__((always_inline)) {
        if (x == nx && y == ny)
            return;
        int next = (ny - y) * 3 + int(nx > x) - int(nx < x);
        if constexpr (structured)
            if (!dir)
                initialDir = next;
        if (dir != next)
            vertex();
        dir = next;
        area += std::int64_t(nx + x) * (ny - y);
        x = nx;
        y = ny;
    };
    int i = start;
    bool down = !hole;
    do {
        auto& a = runs[i];
        if constexpr (!structured) {
            left = std::min(left, a.left);
            right = std::max(right, a.right);
            bottom = std::max(bottom, a.y);
        }
        int& slot = down ? a.down : a.up;
        const int link = slot;
        slot = hierarchy ? visited + int(out.size) : visited;
        if (!link) {
            step(down ? a.right : a.left, a.y);
            down = !down;
            continue;
        }
        int j = std::abs(link);
        auto& b = runs[j];
        // A vertical or diagonal connection is a single segment. Longer
        // compressed links are vertical, so direction still uses a unit dy.
        int nx = down ? b.left : b.right;
        if (link > 0 && std::abs(nx - x) <= 1) {
            int next = (down ? 3 : -3) + (nx - x);
            if constexpr (structured)
                if (!dir)
                    initialDir = next;
            if (dir != next)
                vertex();
            dir = next;
            area += std::int64_t(nx + x) * (b.y - y);
            x = nx;
            y = b.y;
            i = j;
            continue;
        }
        // Arcs consist of horizontal segments and one-row (possibly diagonal)
        // crossings. The crossing uses the first 8-connected pair of pixels.
        auto crossRows = [&](const Run& u, const Run& v, bool descend) {
            if (descend) {
                step(std::max(u.left, v.left - 1), u.y);
                step(std::max(v.left, u.left - 1), v.y);
            } else {
                step(std::min(u.right, v.right + 1), u.y);
                step(std::min(v.right, u.right + 1), v.y);
            }
        };
        crossRows(a, b, down);
        if (link < 0) {
            i += down ? -1 : 1;
            down = !down;
            crossRows(b, runs[i], down);
        } else
            i = j;
        step(down ? runs[i].left : runs[i].right, runs[i].y);
    } while (i != start || down == hole);
    if (!dir)
        vertex(); // isolated point
    // A hole can first be discovered in the middle of a diagonal.
    if constexpr (structured) {
        if (dir && dir == initialDir) {
            graph->points.erase(graph->points.begin() + offset);
            --out.point_size;
        }
    }
    if constexpr (structured)
        graph->rings.push_back({0,
                                hole,
                                parent,
                                {left, top, right - left + 1, bottom - top + 1},
                                std::abs(area) * 0.5,
                                offset,
                                out.point_size - offset});
    else if (out.size < out.capacity)
        out.contours[out.size] = {{left, top, right - left + 1, bottom - top + 1},
                                  std::abs(area) * 0.5,
                                  offset,
                                  out.point_size - offset};
    ++out.size;
}
template <bool savePoints, bool structured = false>
void follow(Run* runs, int begin, int end, ContourBuffer& out, ClassRuns* graph = nullptr) {
    bool inside = false;
    for (int i = begin; i < end; ++i) {
        if (!inside && runs[i].down != visited)
            walk<savePoints, structured>(runs, i, out, graph);
        if (runs[i].down == visited)
            inside = true;
        if (runs[i].up == visited)
            inside = false;
    }
}
struct Stripe {
    int start, firstEnd, last, end;
};
template <class Input>
bool extract(Input a, Run* runs, Stripe& part, int limit, int y0, int y1, u8* tile,
             ThresholdPlan plan) {
    int first = y0, stop = y0;
    const u8* previous = nullptr;
    int prev = part.start, end = prev;
    bool repeated = false;
    for (int y = y0; y < y1; ++y) {
        const u8* row;
        if constexpr (std::is_same_v<Input, TensorView>) {
            if (y >= stop) {
                first = y;
                // Reuse one tile of the workspace for unscaled external contours.
                stop = std::min(y1, y + 12);
                for (int i = first; i < stop; ++i)
                    thresholdBytes(a, i, plan, tile + (i - first) * a.width);
                previous = nullptr;
            }
            row = tile + (y - first) * a.width;
        } else
            row = a.data + y * a.stride;
        // Keep the first and last row of a band. Inside the band there
        // are only vertical links, so no SIMPLE vertex can be lost.
        bool same = previous && !std::memcmp(row, previous, a.width);
        previous = row;
        if (same && repeated) {
            for (int k = prev; k < end; k++)
                runs[k].y = y;
            continue;
        }
        repeated = same;
        const int begin = end;
        int l = -1;
        auto toggle = [&](int x) {
            if (l < 0)
                l = x;
            else {
                if (end == limit)
                    return false;
                runs[end++] = {l, x - 1, y, 0, 0};
                l = -1;
            }
            return true;
        };
        int x = 0;
#if HC_NEON
        // Most background blocks need no edge processing. Pack 64
        // nonzero tests, then enumerate only the transitions in order.
        const uint8x16_t weights = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
        std::uint64_t carry = 0;
        for (; x + 64 <= a.width; x += 64) {
            auto lanes = vld1q_u8_x4(row + x);
            auto any =
                vorrq_u8(vorrq_u8(lanes.val[0], lanes.val[1]), vorrq_u8(lanes.val[2], lanes.val[3]));
            if (!vmaxvq_u8(any)) {
                if (carry && !toggle(x))
                    return false;
                carry = 0;
                continue;
            }
            auto nonzero = [&](int i) { return vbicq_u8(weights, vceqzq_u8(lanes.val[i / 16])); };
            auto a0 = vpaddq_u8(nonzero(0), nonzero(16));
            auto a1 = vpaddq_u8(nonzero(32), nonzero(48));
            auto v = vpaddq_u8(a0, a1);
            auto word =
                vget_lane_u64(vreinterpret_u64_u8(vpadd_u8(vget_low_u8(v), vget_high_u8(v))), 0);
            auto bits = word ^ ((word << 1) | carry);
            carry = word >> 63;
            while (bits) {
                if (!toggle(x + __builtin_ctzll(bits)))
                    return false;
                bits &= bits - 1;
            }
        }
        auto last = vdupq_n_u8(carry ? 0 : 0xff);
        for (; x + 16 <= a.width; x += 16) {
            auto zero = vceqzq_u8(vld1q_u8(row + x));
            auto edge = veorq_u8(zero, vextq_u8(last, zero, 15));
            last = zero;
            auto bits =
                vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(edge), 4)), 0) &
                UINT64_C(0x1111111111111111);
            while (bits) {
                if (!toggle(x + __builtin_ctzll(bits) / 4))
                    return false;
                bits &= bits - 1;
            }
        }
#endif
        for (; x < a.width; x++)
            if ((row[x] != 0) != (l >= 0) && !toggle(x))
                return false;
        if (l >= 0 && !toggle(a.width))
            return false;
        if (y == y0)
            part.firstEnd = end;
        else
            linkRows(runs, prev, begin, begin, end);
        prev = begin;
    }
    part.last = prev;
    part.end = end;
    return true;
}
// Each run costs two transitions. Sample before building the graph so
// very fragmented masks usually pay just the byte tracer's cost. This
// estimate is never relied on for correctness or capacity checks.
bool fragmented(ConstImageView a, std::size_t capacity) {
    if (a.width < 256 || a.height < 64)
        return false;
    constexpr int rows = 32;
    unsigned changes = 0;
    for (int i = 0; i < rows; i++) {
        const int y = int((std::int64_t(2 * i + 1) * a.height) / (2 * rows));
        auto row = a.data + y * a.stride;
        int x = 1;
#if HC_NEON
        for (; x + 16 <= a.width; x += 16) {
            auto prev = vceqzq_u8(vld1q_u8(row + x - 1));
            auto cur = vceqzq_u8(vld1q_u8(row + x));
            changes += u8(0 - vaddvq_u8(veorq_u8(prev, cur)));
        }
#endif
        for (; x < a.width; x++)
            changes += (row[x - 1] != 0) != (row[x] != 0);
    }
    return std::uint64_t(changes) * a.height > 2 * rows * capacity;
}
// XOR adjacent bits to locate both ends of each foreground run. A word
// may end inside a run. Padding bits in the last word are never emitted.
template <class F> void bitIntervals(const u8* row, int width, F emit) {
    int start = -1;
    for (int x = 0; x < width; x += 64) {
        std::uint64_t word;
        std::memcpy(&word, row + x / 8, 8);
        auto changes = word ^ ((word << 1) | std::uint64_t(start >= 0));
        if (width - x < 64)
            changes &= (UINT64_C(1) << (width - x)) - 1;
        while (changes) {
            int i = x + __builtin_ctzll(changes);
            if (start < 0)
                start = i;
            else {
                emit(start, i, 1);
                start = -1;
            }
            changes &= changes - 1;
        }
    }
    if (start >= 0)
        emit(start, width, 1);
}
// In the unscaled external path, convert filtered bits straight to
// workspace runs and link each row before consuming the next.
bool extract(const FilterSource& a, Run* runs, Stripe& part, int limit, int y0, int y1, u8* tile,
             ThresholdPlan) {
    FilterRows filter;
    filter.bind(a, tile);
    int prev = part.start, end = prev;
    for (int y = y0; y < y1; ++y) {
        const int begin = end;
        bool overflow = false;
        auto line = filter.read(y);
        auto emit = [&](int left, int right, u8) {
            if (end == limit)
                overflow = true;
            else
                runs[end++] = {left, right - 1, y, 0, 0};
        };
        if (line == filter.full)
            emit(0, a.width, 1);
        else if (line != filter.empty)
            bitIntervals(line, a.width, emit);
        if (overflow)
            return false;
        if (y == y0)
            part.firstEnd = end;
        else
            linkRows(runs, prev, begin, begin, end);
        prev = begin;
    }
    part.last = prev;
    part.end = end;
    return true;
}
template <class Input>
bool scanRuns(Input a, ContourBuffer& out, Pool& pool, ClassRuns* graph = nullptr,
              ThresholdPlan plan = {}) {
    Run* runs = pool.runs.data();
    const int limit = int(std::min<std::size_t>(INT32_MAX, pool.runs.size()));
    Stripe stripes[64];
    const unsigned n = std::min<unsigned>(a.height, pool.threads);
    pool.run([&](unsigned id) {
        if (id >= n)
            return;
        auto cut = [n](int size, unsigned i) { return int(std::int64_t(size) * i / n); };
        auto& part = stripes[id];
        part.start = 1 + cut(limit - 1, id);
        const int limitEnd = 1 + cut(limit - 1, id + 1), y0 = cut(a.height, id),
                  y1 = cut(a.height, id + 1);
        bool complete =
            extract(a, runs, part, limitEnd, y0, y1, pool.rows.data() + id * 13 * pool.pitch, plan);
        if (!complete)
            part.end = -1;
    });
    // No compacting or re-indexing across thread slices. Only the two rows
    // on either side of a seam still need their up/down links.
    for (unsigned i = 0; i < n; i++) {
        auto& part = stripes[i];
        if (part.end < 0)
            return false;
        if (i)
            linkRows(runs, stripes[i - 1].last, stripes[i - 1].end, part.start, part.firstEnd);
    }
    for (unsigned i = 0; i < n; i++) {
        auto& part = stripes[i];
        if (graph)
            follow<true, true>(runs, part.start, part.end, out, graph);
        else if (out.points)
            follow<true>(runs, part.start, part.end, out);
        else
            follow<false>(runs, part.start, part.end, out);
    }
    return true;
}

// Zero is background, one is unvisited foreground. A traced boundary stores
// 128 + its signed crossing count at the scanline just below this pixel.
// This lets a scan skip nested islands without flood filling the background.
void trace(u8* start, int sx, int sy, const std::ptrdiff_t* step, ContourBuffer& buffer) {
    constexpr int dx[] = {1, 1, 0, -1, -1, -1, 0, 1}, dy[] = {0, -1, -1, -1, 0, 1, 1, 1};
    int x = sx, y = sy, l = x, r = x, b = y;
    u8 *p = start, *first = nullptr;
    int from = 4, previous = -1;
    std::int64_t twice_area = 0;
    const std::size_t offset = buffer.point_size;
    auto vertex = [&] {
        if (buffer.points && buffer.point_size < buffer.point_capacity)
            buffer.points[buffer.point_size] = {x, y};
        buffer.point_size++;
        l = std::min(l, x);
        r = std::max(r, x);
        b = std::max(b, y);
    };
    *p = 128;
    // On the first step all eight neighbours can be empty. Afterwards
    // the previous pixel is always a nonzero sentinel at from+8.
    while (from < 12 && !p[step[from + 1]])
        ++from;
    if (from == 12)
        vertex();
    else
        for (;;) {
            int dir = from + 1;
            while (!p[step[dir]])
                ++dir;
            dir &= 7;
            u8* q = p + step[dir];
            if (p == start && q == first)
                break;
            if (!first)
                first = q;
            if (dir != previous)
                vertex();
            if (*q == 1)
                *q = 128;
            if (dy[dir] > 0)
                ++*p;
            if (dy[dir] < 0)
                --*q;
            twice_area += std::int64_t(2 * x + dx[dir]) * dy[dir];
            x += dx[dir];
            y += dy[dir];
            p = q;
            from = dir ^ 4;
            previous = dir;
        }
    if (buffer.size < buffer.capacity) {
        buffer.contours[buffer.size] = {{l, sy, r - l + 1, b - sy + 1},
                                        std::abs(twice_area) * 0.5,
                                        offset,
                                        buffer.point_size - offset};
    }
    ++buffer.size;
}
} // namespace

Status findContours(ConstImageView a, ContourBuffer& out, Workspace& ws) noexcept {
    if (!valid(a, 1) || (!out.contours && out.capacity))
        return invalid;
    auto pool = Access::pool(ws);
    auto status = check(pool, a.width, a.height);
    if (status != ok)
        return status;
    if (pool->runs.empty())
        return Status::NotReady;
    out.size = out.point_size = 0;
    const std::ptrdiff_t pitch = a.width + 2;
    if (!fragmented(a, pool->runs.size()) && scanRuns(a, out, *pool))
        return finish(out);
    // Extremely fragmented input: reuse the same storage as a byte image.
    u8* base = reinterpret_cast<u8*>(pool->runs.data());
    std::memset(base, 0, pitch);
    std::memset(base + pitch * (a.height + 1), 0, pitch);
    pool->stripes(a.height, [&](int begin, int end, u8*) {
        for (int y = begin; y < end; y++) {
            auto dst = base + pitch * (y + 1) + 1;
            auto src = a.data + a.stride * y;
            dst[-1] = dst[a.width] = 0;
            int x = 0;
#if HC_NEON
            for (; x + 16 <= a.width; x += 16)
                vst1q_u8(dst + x, vminq_u8(vld1q_u8(src + x), vdupq_n_u8(1)));
#endif
            for (; x < a.width; x++)
                dst[x] = src[x] != 0;
        }
    });
    const std::ptrdiff_t step[] = {1, 1 - pitch, -pitch, -pitch - 1, -1, pitch - 1, pitch, pitch + 1,
                                   1, 1 - pitch, -pitch, -pitch - 1, -1, pitch - 1, pitch, pitch + 1};
    for (int y = 0; y < a.height; y++) {
        auto row = base + pitch * (y + 1) + 1;
        int winding = 0;
        for (int x = 0; x < a.width;) {
#if HC_NEON
            if (x + 16 <= a.width) {
                // Consume crossings from one snapshot. Tracing a new seed
                // changes this row, so restart the vector scan afterwards.
                const int baseX = x;
                const auto v = vld1q_u8(row + x);
                auto mask = [](uint8x16_t v) {
                    return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(v), 4)),
                                         0);
                };
                const auto seeds = mask(vceqq_u8(v, vdupq_n_u8(1)));
                const auto crosses =
                    mask(vbicq_u8(vcgtq_u8(v, vdupq_n_u8(1)), vceqq_u8(v, vdupq_n_u8(128))));
                std::uint64_t pending = UINT64_C(0x1111111111111111);
                for (;;) {
                    auto events = pending & (winding ? crosses : crosses | seeds);
                    if (!events) {
                        x = baseX + 16;
                        break;
                    }
                    unsigned bit = __builtin_ctzll(events);
                    x = baseX + bit / 4;
                    if (row[x] == 1) {
                        trace(row + x, x, y, step, out);
                        winding += int(row[x]) - 128;
                        ++x;
                        break;
                    }
                    winding += int(row[x]) - 128;
                    pending &= UINT64_MAX << (bit + 1);
                }
                continue;
            }
#endif
            if (!winding && row[x] == 1)
                trace(row + x, x, y, step, out);
            if (row[x] > 1)
                winding += int(row[x]) - 128;
            x++;
        }
    }
    return finish(out);
}
Status externalContourStats(ConstImageView a, Contour* items, std::size_t capacity,
                            std::size_t& required, Workspace& ws) noexcept {
    ContourBuffer b{items, capacity};
    auto status = findContours(a, b, ws);
    required = b.size;
    return status;
}
} // namespace hc_cv

namespace hc_cv {
namespace {
// Class runs are already ordered by (row, x). A visited endpoint stores
// INT_MIN + its owning ring id. Unvisited links fit in [-runCount,runCount].
// Invert floor(dst * in / out) at a half-open source boundary.
inline int project(int boundary, int in, int out) {
    return int((std::int64_t(boundary) * out + in - 1) / in);
}
void traceClass(ClassRuns& g, Retrieval mode, int sourceHeight, int targetHeight) {
    if (g.runs.size() >= std::size_t(INT32_MAX / 2))
        throw std::bad_alloc();
    Run* runs = g.runs.data();
    int n = int(g.runs.size());
    int prev = 1;
    for (int i = 1; i < n;) {
        int end = i + 1;
        while (end < n && runs[end].y == runs[i].y)
            ++end;
        if (i > 1 && runs[prev].y + 1 == runs[i].y)
            linkRows(runs, prev, i, i, end);
        prev = i;
        i = end;
    }
    // At >2x only the first and last row of each band are present.
    // They have identical runs, so intermediate links are straight vertical
    // lines. Link in compressed space, then restore y BEFORE walking edges
    // to preserve pixel-center area, boxes and the simplification tolerance.
    if (targetHeight > 2 * sourceHeight) {
        const int scale = targetHeight % sourceHeight == 0 ? targetHeight / sourceHeight : 0;
        for (int i = 1; i < n; i++) {
            int y = runs[i].y, boundary = (y + 1) / 2;
            runs[i].y =
                (scale ? boundary * scale : project(boundary, sourceHeight, targetHeight)) - (y & 1);
        }
    }
    g.points.clear();
    g.rings.clear();
    ContourBuffer counter{};
    int background = -1;
    for (int i = 1; i < n; i++) {
        auto& r = runs[i];
        if (i == 1 || runs[i - 1].y != r.y)
            background = -1;
        if (mode == Retrieval::External) {
            if (background < 0 && r.down >= -n)
                walk<true, true>(runs, i, counter, &g);
            if (r.down < -n)
                background = 0;
            if (r.up < -n)
                background = -1;
            continue;
        }
        // Enter foreground on the left, return to background on the right.
        // A newly discovered boundary inherits the region it started in.
        if (r.down >= -n)
            walk<true, true>(runs, i, counter, &g, false, background, true);
        int left = r.down - visited;
        int foreground = g.rings[left].hole ? g.rings[left].parent : left;
        if (r.up >= -n)
            walk<true, true>(runs, i, counter, &g, true, foreground, true);
        int right = r.up - visited;
        background = g.rings[right].hole ? right : g.rings[right].parent;
    }
}
void filterRange(ClassRuns& g, const PolygonOptions& opt, GeometryScratch& scratch, std::size_t begin,
                 std::size_t end) {
    for (std::size_t i = begin; i < end; i++) {
        auto& c = g.rings[i];
        if (c.count < 3 || !c.area || c.area < opt.min_area) {
            c.count = 0;
            continue;
        }
        auto* first = g.points.data() + c.offset;
        if (opt.epsilon > 0) {
            double scale = 1;
            if (opt.relative)
                arcLength({first, c.count}, scale);
            scratch.sorted.resize(c.count);
            PointBuffer buf{scratch.sorted.data(), c.count};
            simplify({first, c.count}, buf, opt.epsilon * scale, true, scratch);
            double area = 0;
            contourArea({buf.points, buf.size}, area);
            if (!area) {
                c.count = 0;
                continue;
            }
            c.count = buf.size;
            std::memcpy(first, buf.points, c.count * sizeof(Point));
        }
    }
}
// Compact after all ranges finish. Dropping a parent drops its descendants.
void compactClass(ClassRuns& g) {
    g.remap.assign(g.rings.size(), -1);
    std::size_t count = 0, used = 0;
    for (std::size_t i = 0; i < g.rings.size(); i++) {
        auto c = g.rings[i];
        if (!c.count)
            continue;
        if (c.parent >= 0) {
            c.parent = g.remap[c.parent];
            if (c.parent < 0)
                continue;
        }
        if (c.offset != used)
            std::memmove(g.points.data() + used, g.points.data() + c.offset, c.count * sizeof(Point));
        c.offset = used;
        used += c.count;
        g.remap[i] = int(count);
        g.rings[count++] = c;
    }
    g.rings.resize(count);
    g.points.resize(used);
}
template <bool binary, bool scaled = false, class Input>
Status polygons(Input a, PolygonBuffer& out, Workspace& ws, const PolygonOptions& opt, bool raw,
                int width = 0, int height = 0, float cutoff = 0) try {
    if constexpr (!scaled) {
        width = a.width;
        height = a.height;
    } else if (!dimensions(width, height))
        return invalid;
    constexpr bool tensor = std::is_same_v<Input, TensorView>;
    constexpr bool filtered = std::is_same_v<Input, FilterSource>;
    constexpr bool packed = tensor && binary;
    ThresholdPlan plan{};
    if constexpr (tensor) {
        std::size_t extent;
        if constexpr (packed)
            if (a.channels != 1 || !std::isfinite(cutoff))
                return invalid;
        if (!normalizeTensor(a, extent))
            return invalid;
        if constexpr (packed)
            plan = thresholdPlan(a, cutoff);
    } else if constexpr (!filtered) {
        if (!valid(a, 1))
            return invalid;
    }
    if ((out.capacity && !out.polygons) || (out.point_capacity && !out.points) || opt.background < -1 ||
        opt.background > 255 || !std::isfinite(opt.min_area) || opt.min_area < 0 ||
        !std::isfinite(opt.epsilon) || opt.epsilon < 0 ||
        (opt.retrieval != Retrieval::External && opt.retrieval != Retrieval::Tree))
        return invalid;
    auto p = Access::pool(ws);
    auto status = check(p, width, height);
    if (status != ok)
        return status;
    auto& cache = p->scratch();
    auto& classes = cache.classes;
    u8 active[256];
    int count = 0;
    if constexpr ((!scaled && binary) || packed || filtered) {
        bool direct = opt.retrieval == Retrieval::External && !p->runs.empty() && width == a.width &&
                      height == a.height;
        if constexpr (!packed && !filtered)
            direct = direct && !fragmented(a, p->runs.size());
        if (direct) {
            auto& g = classes[1];
            g.points.clear();
            g.rings.clear();
            ContourBuffer counter{};
            if (scanRuns(a, counter, *p, &g, plan))
                active[count++] = 1;
        }
    }
    if (!count) {
        // One scan in disjoint stripes. Group by class and restore raster
        // order before linking, including contacts at stripe boundaries.
        const int rowsToScan = std::min(height, 2 * a.height);
        unsigned parts = std::min<unsigned>(p->threads, 1 + rowsToScan / 64);
        cache.stripes.resize(parts - 1);
        for (auto& g : classes)
            g.runs.clear();
        status = parallelItems(*p, parts, [&](std::size_t part, unsigned worker) {
            if (part)
                for (auto& rows : cache.stripes[part - 1])
                    rows.clear();
            int y0 = int(part * rowsToScan / parts), y1 = int((part + 1) * rowsToScan / parts);
            // Decode small, adjacent blocks into the worker's existing row
            // buffer. Repeated projected rows share the same decoded pixels.
            FilterRows filter;
            if constexpr (filtered)
                filter.init(a, *p, worker);
            u8* tile = nullptr;
            int tileStart = 0, tileEnd = 0, tileRows = 0;
            const int rowBytes = packed ? ((a.width + 63) / 64) * 8 : a.width;
            if constexpr (tensor) {
                auto room = 13 * p->pitch;
                tile = p->rows.data() + worker * room;
                tileRows = std::min<int>(12, int(room / rowBytes));
                if (!tileRows) {
                    auto& row = cache.geometry[worker].labelRow;
                    row.resize(rowBytes);
                    tile = row.data();
                    tileRows = 1;
                }
                if (height < a.height)
                    tileRows = 1;
            }
            const int scale = scaled && width % a.width == 0 ? width / a.width : 0;
            for (int y = y0; y < y1; y++) {
                int source = y;
                if constexpr (scaled)
                    source = height == a.height      ? y
                             : height > 2 * a.height ? y / 2
                                                     : int(std::int64_t(y) * a.height / height);
                const u8* row;
                if constexpr (filtered) {
                    row = filter.read(source);
                } else if constexpr (tensor) {
                    if (source >= tileEnd) {
                        tileStart = source;
                        tileEnd = std::min(a.height, source + tileRows);
                        if constexpr (packed) {
                            for (int i = source; i < tileEnd; ++i)
                                thresholdBits(a, i, plan, tile + (i - source) * rowBytes);
                        } else
                            decodeLabelRows(a, tileStart, tileEnd - tileStart, tile);
                    }
                    row = tile + (source - tileStart) * rowBytes;
                } else
                    row = a.data + source * a.stride;
                auto emit = [&](int x, int end, u8 id) {
                    if (binary ? !id : id == opt.background)
                        return;
                    if constexpr (scaled) {
                        if (scale) {
                            x *= scale;
                            end *= scale;
                        } else {
                            x = project(x, a.width, width);
                            end = project(end, a.width, width);
                            if (x == end)
                                return;
                        }
                    }
                    auto& rows = part ? cache.stripes[part - 1][id] : classes[id].runs;
                    if (!part && rows.empty())
                        rows.push_back({});
                    if constexpr (scaled) {
                        // A disappearing interval in a downsample may merge
                        // two runs. The sentinel at index zero is never a run.
                        if (width < a.width && rows.size() > std::size_t(!part) && rows.back().y == y &&
                            rows.back().right + 1 == x) {
                            rows.back().right = end - 1;
                            return;
                        }
                    }
                    rows.push_back({x, end - 1, y, 0, 0});
                };
                if constexpr (packed || filtered)
                    bitIntervals(row, a.width, emit);
                else
                    intervals<binary>(row, a.width, emit);
            }
        });
        if (status != ok)
            return status;
        for (int i = 0; i < 256; i++) {
            bool any = !classes[i].runs.empty();
            for (auto& stripe : cache.stripes)
                any |= !stripe[i].empty();
            if (any)
                active[count++] = u8(i);
        }
        status = parallelItems(*p, count, [&](std::size_t i, unsigned worker) {
            auto id = active[i];
            auto& g = classes[id];
            if (g.runs.empty())
                g.runs.push_back({});
            for (auto& stripe : cache.stripes) {
                auto& rows = stripe[id];
                g.runs.insert(g.runs.end(), rows.begin(), rows.end());
            }
            traceClass(g, opt.retrieval, a.height, height);
            if (!raw && count > 1) {
                filterRange(g, opt, cache.geometry[worker], 0, g.rings.size());
                compactClass(g);
            }
        });
        if (status != ok)
            return status;
    }
    if (!raw && count == 1) {
        auto& g = classes[active[0]];
        status = parallelItems(*p, (g.rings.size() + 31) / 32, [&](std::size_t block, unsigned worker) {
            filterRange(g, opt, cache.geometry[worker], block * 32,
                        std::min(g.rings.size(), (block + 1) * 32));
        });
        if (status != ok)
            return status;
        compactClass(g);
    }
    out.size = out.point_size = 0;
    for (int i = 0; i < count; i++) {
        const auto& g = classes[active[i]];
        out.size += g.rings.size();
        out.point_size += g.points.size();
    }
    if (out.size > out.capacity || out.size > INT32_MAX || out.point_size > out.point_capacity)
        return Status::InsufficientCapacity;
    std::size_t base = 0, offset = 0;
    for (int i = 0; i < count; i++) {
        auto id = active[i];
        const auto& g = classes[id];
        std::size_t j = base;
        for (auto c : g.rings) {
            c.class_id = id;
            c.offset += offset;
            if (c.parent >= 0)
                c.parent += int(base);
            out.polygons[j++] = c;
        }
        if (!g.points.empty())
            std::copy(g.points.begin(), g.points.end(), out.points + offset);
        base = j;
        offset += g.points.size();
    }
    return ok;
} catch (...) {
    return Status::AllocationFailed;
}
} // namespace
Status findClassContours(ConstImageView a, PolygonBuffer& out, Workspace& w, Retrieval mode,
                         int background) noexcept {
    return polygons<false>(a, out, w, {0, 0, mode, background}, true);
}
Status findContours(ConstImageView a, PolygonBuffer& out, Workspace& w, Retrieval mode) noexcept {
    return polygons<true>(a, out, w, {0, 0, mode}, true);
}
Status maskToPolygons(ConstImageView a, PolygonBuffer& out, Workspace& w, PolygonOptions opt) noexcept {
    return polygons<true>(a, out, w, opt, false);
}
Status labelMapToPolygons(ConstImageView a, PolygonBuffer& out, Workspace& w,
                          PolygonOptions opt) noexcept {
    return polygons<false>(a, out, w, opt, false);
}
Status resizeMaskToPolygons(ConstImageView a, int width, int height, PolygonBuffer& out, Workspace& w,
                            PolygonOptions opt) noexcept {
    return polygons<true, true>(a, out, w, opt, false, width, height);
}
Status thresholdToPolygons(TensorView a, float cutoff, int width, int height, PolygonBuffer& out,
                           Workspace& ws, PolygonOptions opt) noexcept {
    return polygons<true, true>(a, out, ws, opt, false, width, height, cutoff);
}
Status binaryCloseOpenToPolygons(ConstImageView a, PolygonBuffer& out, Workspace& ws,
                                 PolygonOptions opt) noexcept {
    if (!valid(a, 1))
        return invalid;
    return polygons<true, true>(FilterSource{a.width, a.height, a}, out, ws, opt, false, a.width,
                                a.height);
}
Status bgrCloseOpenToPolygons(ConstImageView a, Rules rules, PolygonBuffer& out, Workspace& ws,
                              PolygonOptions opt) noexcept {
    if (!valid(a, 3) || !valid(rules))
        return invalid;
    const BgrPlan plan(rules);
    FilterSource source{a.width, a.height, a};
    source.bgr = &plan;
    return polygons<true, true>(source, out, ws, opt, false, a.width, a.height);
}
Status nv12CloseOpenToPolygons(NV12View a, const ColorLUT& lut, PolygonBuffer& out, Workspace& ws,
                               PolygonOptions opt) noexcept {
    if (!dimensions(a.width, a.height) || (a.width & 1) || (a.height & 1) ||
        !span(a.y, a.height, a.y_stride, a.width) || !span(a.uv, a.height / 2, a.uv_stride, a.width))
        return invalid;
    auto table = Access::table(lut);
    if (!table)
        return Status::NotReady;
    return polygons<true, true>(FilterSource{a.width, a.height, {}, a, table}, out, ws, opt, false,
                                a.width, a.height);
}
Status thresholdCloseOpenToPolygons(TensorView a, float cutoff, int width, int height,
                                    PolygonBuffer& out, Workspace& ws, PolygonOptions opt) noexcept {
    std::size_t extent;
    if (a.channels != 1 || !std::isfinite(cutoff) || !normalizeTensor(a, extent))
        return invalid;
    FilterSource source{a.width, a.height, {}, {}, nullptr, a, thresholdPlan(a, cutoff)};
    return polygons<true, true>(source, out, ws, opt, false, width, height);
}
Status argmaxToPolygons(TensorView a, int width, int height, PolygonBuffer& out, Workspace& w,
                        PolygonOptions opt) noexcept {
    return polygons<false, true>(a, out, w, opt, false, width, height);
}
Status resizeLabelMapToPolygons(ConstImageView a, int width, int height, PolygonBuffer& out,
                                Workspace& w, PolygonOptions opt) noexcept {
    return polygons<false, true>(a, out, w, opt, false, width, height);
}
} // namespace hc_cv
