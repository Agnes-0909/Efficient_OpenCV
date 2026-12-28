#include "internal.h"

namespace hc_cv {
using namespace detail;
namespace {
bool validRing(Ring a) {
    return (!a.count || a.points) && a.count <= INT32_MAX;
}
bool same(Point a, Point b) {
    return a.x == b.x && a.y == b.y;
}
double norm2(double x, double y) {
    return x * x + y * y;
}
double dist2(Point a, Point b) {
    return norm2(double(a.x) - b.x, double(a.y) - b.y);
}
double cross(Point o, Point a, Point b) {
    return (double(a.x) - o.x) * (double(b.y) - o.y) - (double(a.y) - o.y) * (double(b.x) - o.x);
}
double segment2(Point a, Point b, PointF p) {
    double x = double(b.x) - a.x, y = double(b.y) - a.y, u = p.x - a.x, v = p.y - a.y;
    double length = norm2(x, y), dot = x * u + y * v;
    if (dot <= 0)
        return norm2(u, v);
    if (dot >= length)
        return norm2(u - x, v - y);
    double d = x * v - y * u;
    return d * d / length;
}
void hullOf(Ring a, GeometryScratch& work) {
    auto& sorted = work.sorted;
    auto& hull = work.hull;
    hull.clear();
    if (!a.count)
        return;
    sorted.assign(a.points, a.points + a.count);
    std::sort(sorted.begin(), sorted.end(),
              [](Point x, Point y) { return x.x == y.x ? x.y < y.y : x.x < y.x; });
    sorted.erase(std::unique(sorted.begin(), sorted.end(), same), sorted.end());
    if (sorted.size() < 3) {
        hull = sorted;
        return;
    }
    auto append = [&](Point p, std::size_t base) {
        while (hull.size() >= base + 2 && cross(hull[hull.size() - 2], hull.back(), p) <= 0)
            hull.pop_back();
        hull.push_back(p);
    };
    for (auto p : sorted)
        append(p, 0);
    auto base = hull.size() - 1;
    for (auto i = sorted.size() - 1; i > 0; i--)
        append(sorted[i - 1], base);
    hull.pop_back();
}
bool validOutput(Ring a, const PointBuffer& out) {
    if (!validRing(a) || (out.capacity && !out.points) || out.capacity > SIZE_MAX / sizeof(Point))
        return false;
    if (!a.count || !out.capacity)
        return true;
    auto begin = std::uintptr_t(a.points), dst = std::uintptr_t(out.points);
    return begin <= dst ? dst - begin >= a.count * sizeof(Point)
                        : begin - dst >= out.capacity * sizeof(Point);
}
} // namespace

Status arcLength(Ring a, double& length, bool closed) noexcept {
    if (!validRing(a))
        return invalid;
    length = 0;
    for (std::size_t i = 1; i < a.count; i++)
        length += std::sqrt(dist2(a.points[i], a.points[i - 1]));
    if (closed && a.count)
        length += std::sqrt(dist2(a.points[0], a.points[a.count - 1]));
    return ok;
}
Status contourArea(Ring a, double& area, bool oriented) noexcept {
    if (!validRing(a))
        return invalid;
    area = 0;
    for (std::size_t i = 2; i < a.count; i++)
        area += cross(a.points[0], a.points[i - 1], a.points[i]);
    area *= 0.5;
    if (!oriented)
        area = std::abs(area);
    return ok;
}
Status moments(Ring a, Moments& m) noexcept {
    if (!validRing(a))
        return invalid;
    m = {};
    for (std::size_t i = 0, j = a.count - 1; i < a.count; j = i++) {
        double x = a.points[j].x, y = a.points[j].y, u = a.points[i].x, v = a.points[i].y;
        double d = x * v - y * u;
        m.m00 += d;
        m.m10 += d * (x + u);
        m.m01 += d * (y + v);
        m.m20 += d * (x * x + x * u + u * u);
        m.m02 += d * (y * y + y * v + v * v);
        m.m11 += d * (2 * x * y + x * v + u * y + 2 * u * v);
    }
    if (!m.m00) {
        m = {};
        return ok;
    }
    double s = m.m00 < 0 ? -1 : 1;
    m.m00 *= s / 2;
    m.m10 *= s / 6;
    m.m01 *= s / 6;
    m.m20 *= s / 12;
    m.m02 *= s / 12;
    m.m11 *= s / 24;
    return ok;
}
namespace {
// The integer contour API uses perpendicular distance to the supporting
// line. Work with cross products until the single tolerance decision.
template <class Coord, class Get>
std::size_t farthest(Get get, std::size_t l, std::size_t r, double tol) {
    auto a = get(l), b = get(r);
    Coord dx = Coord(b.x) - a.x, dy = Coord(b.y) - a.y;
    Coord greatest = 0;
    std::size_t split = l;
    for (auto i = l + 1; i < r; i++) {
        auto p = get(i);
        Coord d = std::abs(dx * (Coord(p.y) - a.y) - dy * (Coord(p.x) - a.x));
        if (d > greatest) {
            greatest = d;
            split = i;
        }
    }
    return double(greatest) * greatest > tol * (double(dx) * dx + double(dy) * dy) ? split : l;
}
// Compact nearly collinear forward turns. A removed vertex and its
// successor form one step. At a closed seam the first vertex may change.
std::size_t finishCurve(Point* points, std::size_t size, double tol, bool closed) {
    if (size < 3)
        return size;
    auto prev = points[closed ? size - 1 : 0];
    std::size_t begin = closed ? 0 : 1;
    std::size_t write = begin, keep = size;
    auto current = points[begin];
    const std::size_t stop = size - begin;
    for (std::size_t i = begin; i < stop && keep > 2;) {
        auto next = points[i + 1 == size ? 0 : i + 1];
        double x = double(next.x) - prev.x, y = double(next.y) - prev.y;
        double u = double(current.x) - prev.x, v = double(current.y) - prev.y;
        double det = x * v - y * u;
        bool skip = x != 0 && y != 0 && det * det <= 0.5 * tol * (x * x + y * y) &&
                    u * (x - u) + v * (y - v) >= 0;
        if (skip) {
            --keep;
            prev = next;
            i += 2;
            current = points[i >= size ? i - size : i];
        } else {
            prev = current;
            current = next;
            ++i;
        }
        points[write++] = prev;
    }
    if (!closed)
        points[write] = current;
    return keep;
}
} // namespace
void detail::simplify(Ring a, PointBuffer& out, double eps, bool closed, GeometryScratch& g) {
    out.size = 0;
    const auto n = a.count;
    if (!n)
        return;
    // Even a capacity query needs the entire intermediate curve for cleanup.
    auto work = out.points;
    if (out.capacity < n) {
        g.sorted.resize(n);
        work = g.sorted.data();
    }
    auto get = [&](std::size_t k) { return a.points[k < n ? k : k - n]; };
    const double tol = eps * eps;
    auto& stack = g.stack;
    stack.clear();
    unsigned range = 0;
    for (std::size_t i = 0; i < n; i++)
        range |= unsigned(a.points[i].x) | unsigned(a.points[i].y);
    // An open path with equal endpoints needs a split but retains the
    // open endpoint policy in the final pass.
    bool cycle = closed || same(get(0), get(n - 1));
    if (cycle) {
        std::size_t start = 0, next = 0;
        // In image coordinates both squared distances and cross products fit
        // signed 32 bits. Scan the two contiguous arcs in order (first tie wins).
        auto diameter = [&](auto zero) {
            using Coord = decltype(zero);
            Coord best = 0;
            for (int pass = 0; pass < (closed ? 3 : 1); ++pass) {
                start = next;
                best = 0;
                auto origin = a.points[start];
                auto scan = [&](std::size_t l, std::size_t r) {
                    for (auto i = l; i < r; ++i) {
                        Coord x = Coord(a.points[i].x) - origin.x, y = Coord(a.points[i].y) - origin.y;
                        Coord d = x * x + y * y;
                        if (d > best) {
                            next = i;
                            best = d;
                        }
                    }
                };
                scan(start + 1, n);
                scan(0, start);
            }
            return double(best);
        };
        double best = range < 32768 ? diameter(0) : diameter(0.);
        if (best <= tol)
            work[out.size++] = get(start);
        else {
            if (next < start)
                next += n;
            stack.push_back({next, start + n});
            stack.push_back({start, next});
        }
    } else
        stack.push_back({0, n - 1});
    // Bound the integer cross product by 2*32767^2. Promote before
    // subtraction for arbitrary coordinates outside the image domain.
    auto visit = [&](auto zero) {
        while (!stack.empty()) {
            auto part = stack.back();
            stack.pop_back();
            auto l = part.first, r = part.last;
            while (l + 1 < r) {
                auto pivot = farthest<decltype(zero)>(get, l, r, tol);
                if (pivot == l)
                    break;
                stack.push_back({pivot, r});
                r = pivot;
            }
            work[out.size++] = get(l);
        }
    };
    if (range < 32768)
        visit(0);
    else
        visit(0.);
    if (!cycle)
        work[out.size++] = get(n - 1);
    out.size = finishCurve(work, out.size, tol, closed);
    if (work != out.points && out.capacity)
        std::copy_n(work, std::min(out.size, out.capacity), out.points);
}
Status approxPolyDPBatch(const Ring* rings, std::size_t count, PointBuffer* out, double eps,
                         Workspace& ws, bool closed) noexcept try {
    auto pool = Access::pool(ws);
    if (!pool)
        return Status::NotReady;
    if ((count && (!rings || !out)) || !(eps >= 0 && eps < 1e30))
        return invalid;
    for (std::size_t i = 0; i < count; i++)
        if (!validOutput(rings[i], out[i]))
            return invalid;
    auto& g = pool->scratch().geometry;
    auto status = parallelItems(*pool, count, [&](std::size_t i, unsigned id) {
        simplify(rings[i], out[i], eps, closed, g[id]);
    });
    if (status != ok)
        return status;
    for (std::size_t i = 0; i < count; i++)
        if (out[i].size > out[i].capacity)
            return Status::InsufficientCapacity;
    return ok;
} catch (...) {
    return Status::AllocationFailed;
}
Status approxPolyDP(Ring a, PointBuffer& out, double eps, Workspace& ws, bool closed) noexcept {
    return approxPolyDPBatch(&a, 1, &out, eps, ws, closed);
}
Status convexHull(Ring a, PointBuffer& out, Workspace& ws) noexcept try {
    if (!validOutput(a, out))
        return invalid;
    auto p = Access::pool(ws);
    if (!p)
        return Status::NotReady;
    auto& g = p->scratch().geometry[0];
    hullOf(a, g);
    out.size = g.hull.size();
    if (out.size > out.capacity)
        return Status::InsufficientCapacity;
    if (out.size)
        std::copy(g.hull.begin(), g.hull.end(), out.points);
    return ok;
} catch (...) {
    return Status::AllocationFailed;
}
Status minAreaRect(Ring a, RotatedRect& out, Workspace& ws) noexcept try {
    if (!validRing(a) || !a.count)
        return invalid;
    auto p = Access::pool(ws);
    if (!p)
        return Status::NotReady;
    auto& g = p->scratch().geometry[0];
    hullOf(a, g);
    const auto& h = g.hull;
    auto n = h.size();
    if (n == 1) {
        out = {{double(h[0].x), double(h[0].y)}, 0, 0, 0};
        return ok;
    }
    // Convex hull edges rotate monotonically. Track four support vertices.
    std::size_t support[4] = {};
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; i++) {
        auto b = h[(i + 1) % n];
        double dx = double(b.x) - h[i].x, dy = double(b.y) - h[i].y;
        auto maxDot = [&](int k, double x, double y) {
            auto dot = [&](std::size_t j) { return x * h[j].x + y * h[j].y; };
            auto& v = support[k];
            if (!i) {
                for (std::size_t j = 1; j < n; j++)
                    if (dot(j) > dot(v))
                        v = j;
            } else
                while (dot((v + 1) % n) > dot(v))
                    v = (v + 1) % n;
            return dot(v);
        };
        double u0 = -maxDot(0, -dx, -dy), u1 = maxDot(1, dx, dy);
        double v0 = -maxDot(2, dy, -dx), v1 = maxDot(3, -dy, dx);
        double z = norm2(dx, dy), area = (u1 - u0) * (v1 - v0) / z;
        if (area < best) {
            best = area;
            double u = (u1 + u0) / (2 * z), v = (v1 + v0) / (2 * z);
            out = {{u * dx - v * dy, u * dy + v * dx},
                   (u1 - u0) / std::sqrt(z),
                   (v1 - v0) / std::sqrt(z),
                   std::atan2(dy, dx) * 57.29577951308232};
        }
    }
    return ok;
} catch (...) {
    return Status::AllocationFailed;
}
Status pointPolygonTest(Ring a, PointF p, double& result, bool measure) noexcept {
    if (!validRing(a) || !a.count || !std::isfinite(p.x) || !std::isfinite(p.y))
        return invalid;
    bool inside = false;
    double nearest = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0, j = a.count - 1; i < a.count; j = i++) {
        auto u = a.points[i], v = a.points[j];
        auto d = segment2(u, v, p);
        if (!d) {
            result = 0;
            return ok;
        }
        nearest = std::min(nearest, d);
        if ((u.y > p.y) != (v.y > p.y) &&
            p.x < u.x + (p.y - u.y) * (double(v.x) - u.x) / (double(v.y) - u.y))
            inside = !inside;
    }
    result = (inside ? 1 : -1) * (measure ? std::sqrt(nearest) : 1);
    return ok;
}
Status perspectiveTransform(Ring a, PointF* out, const double* matrix) noexcept {
    if (!validRing(a) || !matrix || (!out && a.count))
        return invalid;
    double m[9];
    for (int i = 0; i < 9; i++) {
        if (!std::isfinite(matrix[i]))
            return invalid;
        m[i] = matrix[i];
    }
    std::size_t i = 0;
#if HC_NEON
    static_assert(sizeof(Point) == 2 * sizeof(int) && sizeof(PointF) == 2 * sizeof(double));
    const auto bound = vdupq_n_f64(std::numeric_limits<double>::max());
    auto valid = vdupq_n_u64(UINT64_MAX);
    auto pair = [&](float64x2_t x, float64x2_t y, PointF* dst) {
        auto dot = [&](int k) {
            return vaddq_f64(vfmaq_n_f64(vmulq_n_f64(y, m[k + 1]), x, m[k]), vdupq_n_f64(m[k + 2]));
        };
        auto w = dot(6);
        // Keep FP64 division, including nonzero subnormal denominators.
        auto zero = vceqzq_f64(w);
        valid = vandq_u64(valid, vbicq_u64(vcaleq_f64(w, bound), zero));
        w = vbslq_f64(zero, vdupq_n_f64(1.), w);
        auto u = vdivq_f64(dot(0), w), v = vdivq_f64(dot(3), w);
        valid = vandq_u64(valid, vandq_u64(vcaleq_f64(u, bound), vcaleq_f64(v, bound)));
        auto first = vzip1q_f64(u, v), second = vzip2q_f64(u, v);
        std::memcpy(dst, &first, sizeof(first));
        std::memcpy(dst + 1, &second, sizeof(second));
    };
    for (; i + 4 <= a.count; i += 4) {
        int32x4_t lo, hi;
        std::memcpy(&lo, a.points + i, sizeof(lo));
        std::memcpy(&hi, a.points + i + 2, sizeof(hi));
        auto x = vuzp1q_s32(lo, hi), y = vuzp2q_s32(lo, hi);
        pair(vcvtq_f64_s64(vmovl_s32(vget_low_s32(x))), vcvtq_f64_s64(vmovl_s32(vget_low_s32(y))),
             out + i);
        pair(vcvtq_f64_s64(vmovl_high_s32(x)), vcvtq_f64_s64(vmovl_high_s32(y)), out + i + 2);
    }
    if (!vminvq_u32(vreinterpretq_u32_u64(valid)))
        return invalid;
#endif
    for (; i < a.count; i++) {
        auto p = a.points[i];
        double w = m[6] * p.x + m[7] * p.y + m[8];
        if (!w || !std::isfinite(w))
            return invalid;
        out[i] = {(m[0] * p.x + m[1] * p.y + m[2]) / w, (m[3] * p.x + m[4] * p.y + m[5]) / w};
        if (!std::isfinite(out[i].x) || !std::isfinite(out[i].y))
            return invalid;
    }
    return ok;
}
namespace {
// LINE_8 clips the endpoints before initializing its raster error.
// Intersections are truncated toward zero, in input order, y before x.
bool clip(Point& a, Point& b, int w, int h) {
    using I = std::int64_t;
    auto axis = [](int& i, int& u, int& j, int& v, int limit) {
        if ((i < 0 && j < 0) || (i >= limit && j >= limit))
            return false;
        auto cut = [&](int& p, int& q, int end, int other) {
            if (p >= 0 && p < limit)
                return;
            int target = p < 0 ? 0 : limit - 1;
            q = int(I(q) + I((double(target) - p) * (double(other) - q) / (double(end) - p)));
            p = target;
        };
        cut(i, u, j, v);
        cut(j, v, i, u);
        return true;
    };
    if ((a.x < 0 && b.x < 0) || (a.x >= w && b.x >= w))
        return false;
    return axis(a.y, a.x, b.y, b.x, h) && axis(a.x, a.y, b.x, b.y, w);
}
void edge(ImageView dst, Point a, Point b, u8 v) {
    auto inside = [&](Point pt) {
        return unsigned(pt.x) < unsigned(dst.width) && unsigned(pt.y) < unsigned(dst.height);
    };
    if ((!inside(a) || !inside(b)) && !clip(a, b, dst.width, dst.height))
        return;
    if (a.x > b.x)
        std::swap(a, b);
    int dx = b.x - a.x, dy = std::abs(b.y - a.y);
    auto p = dst.data + a.y * dst.stride + a.x;
    if (!dy) {
        std::memset(p, v, dx + 1);
        return;
    }
    int length = std::max(dx, dy), minor = std::min(dx, dy);
    auto vertical = std::ptrdiff_t(dst.stride) * (a.y < b.y ? 1 : -1);
    std::ptrdiff_t majorStep = dy > dx ? vertical : 1, minorStep = dy > dx ? 1 : vertical;
    int error = (length - 1) / 2;
    *p = v;
    for (int k = 0; k < length; k++) {
        error += minor;
        p += majorStep;
        if (error >= length) {
            error -= length;
            p += minorStep;
        }
        *p = v;
    }
}
constexpr std::int64_t unit = 65536;
} // namespace
Status fillPoly(ImageView dst, const Ring* rings, std::size_t count, u8 value, Workspace& ws) noexcept
    try {
    if (!valid(dst, 1) || (!rings && count))
        return invalid;
    auto pool = Access::pool(ws);
    auto status = check(pool, dst.width, dst.height);
    if (status != ok)
        return status;
    int top = dst.height, bottom = -1;
    for (std::size_t r = 0; r < count; r++) {
        if (!validRing(rings[r]))
            return invalid;
        for (std::size_t i = 0; i < rings[r].count; i++) {
            int y = rings[r].points[i].y;
            top = std::min(top, y);
            bottom = std::max(bottom, y);
        }
    }
    top = std::max(0, top);
    bottom = std::min(dst.height - 1, bottom);
    if (top > bottom)
        return ok;
    auto& scratch = pool->scratch();
    auto& heads = scratch.heads;
    auto& edges = scratch.edges;
    constexpr auto nil = std::size_t(-1);
    heads.assign(bottom - top + 1, nil);
    edges.clear();
    // Bucket each crossing once. The half-open y interval counts a shared
    // vertex exactly as the even-odd test (a.y>y)!=(b.y>y) does.
    for (std::size_t r = 0; r < count; r++) {
        auto ring = rings[r];
        for (std::size_t i = 0, j = ring.count - 1; i < ring.count; j = i++) {
            Point a = ring.points[j], b = ring.points[i];
            int start = std::max(top, std::min(a.y, b.y));
            int end = std::min(bottom + 1, std::max(a.y, b.y));
            if (start >= end)
                continue;
            auto& head = heads[start - top];
            // Fill spans use the original unclipped line. Quantize the
            // slope once, and skip invisible rows at that fixed slope.
            if (a.y > b.y)
                std::swap(a, b);
            auto dx = (std::int64_t(b.x) - a.x) * unit / (std::int64_t(b.y) - a.y);
            auto x = a.x * unit + (std::int64_t(start) - a.y) * dx;
            edges.push_back({x, dx, start, end, head});
            head = edges.size() - 1;
        }
    }
    auto rows = bottom - top + 1;
    auto parts = edges.empty() ? 0 : std::min(int(pool->threads), (rows + 15) / 16);
    if (parts)
        status = parallelItems(*pool, parts, [&](std::size_t block, unsigned id) {
            auto& xs = scratch.geometry[id].intersections;
            auto& active = scratch.geometry[id].active;
            active.clear();
            int begin = top + int(rows * block / parts), end = top + int(rows * (block + 1) / parts);
            // Seed edges spanning the stripe boundary. All buckets are immutable.
            if (block)
                for (std::size_t i = 0; i < edges.size(); i++)
                    if (edges[i].start < begin && edges[i].end > begin)
                        active.push_back(i);
            for (int y = begin; y < end; y++) {
                for (auto i = heads[y - top]; i != nil; i = edges[i].next)
                    active.push_back(i);
                xs.clear();
                std::size_t keep = 0;
                for (auto i : active) {
                    const auto& e = edges[i];
                    if (y >= e.end)
                        continue;
                    active[keep++] = i;
                    xs.push_back(e.x + (y - e.start) * e.dx);
                }
                active.resize(keep);
                std::sort(xs.begin(), xs.end());
                for (std::size_t i = 1; i < xs.size(); i += 2) {
                    auto l = std::max<std::int64_t>(0, xs[i - 1] + unit - 1) / unit;
                    if (xs[i] < 0)
                        continue;
                    auto r = std::min<std::int64_t>(dst.width - 1, xs[i] / unit);
                    if (l <= r)
                        std::memset(dst.data + y * dst.stride + int(l), value, int(r - l) + 1);
                }
            }
        });
    if (status != ok)
        return status;
    for (std::size_t r = 0; r < count; r++) {
        auto ring = rings[r];
        for (std::size_t i = 0, j = ring.count - 1; i < ring.count; j = i++)
            edge(dst, ring.points[j], ring.points[i], value);
    }
    return ok;
} catch (...) {
    return Status::AllocationFailed;
}
} // namespace hc_cv
