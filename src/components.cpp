#include "internal.h"
namespace hc_cv {
using namespace detail;
namespace {
Status components(ConstImageView a, LabelView labels, Component* stats, std::size_t capacity,
                  std::size_t& required, Workspace& ws, int connectivity, bool withStats) try {
    if (!valid(a, 1) || labels.width != a.width || labels.height != a.height ||
        (connectivity != 4 && connectivity != 8) || (capacity && !stats) || labels.stride % 4 ||
        std::uintptr_t(labels.data) % 4)
        return invalid;
    auto data = reinterpret_cast<u8*>(labels.data);
    if (!span(data, a.height, labels.stride, 4 * a.width) ||
        overlaps(a, {data, a.width * 4, a.height, labels.stride}))
        return invalid;
    auto pool = Access::pool(ws);
    auto s = check(pool, a.width, a.height);
    if (s != ok)
        return s;
    auto& tmp = pool->scratch();
    auto& runs = tmp.components;
    auto& parent = tmp.parents;
    parent.clear();
    parent.push_back(0);
    runs.clear();
    auto root = [&](int id) {
        while (id != parent[id]) {
            parent[id] = parent[parent[id]];
            id = parent[id];
        }
        return id;
    };
    // Join only overlapping intervals of adjacent rows. Union towards the
    // smallest provisional id preserves first-occurrence ordering.
    std::size_t prev = 0;
    int pad = connectivity == 8;
    for (int y = 0; y < a.height; y++) {
        auto end = runs.size();
        intervals<true>(a.data + y * a.stride, a.width, [&](int x, int right, u8 fg) {
            if (!fg)
                return;
            int id = 0;
            while (prev < end && runs[prev].end + pad <= x)
                ++prev;
            for (auto i = prev; i < end && runs[i].x < right + pad; i++) {
                int node = root(runs[i].id);
                if (!id)
                    id = node;
                else {
                    parent[std::max(id, node)] = std::min(id, node);
                    id = std::min(id, node);
                }
            }
            if (!id) {
                if (parent.size() >= INT32_MAX)
                    throw std::bad_alloc();
                id = int(parent.size());
                parent.push_back(id);
            }
            runs.push_back({x, right, y, id});
        });
        prev = end;
    }
    required = 1;
    for (std::size_t i = 1; i < parent.size(); i++)
        parent[i] = parent[i] == int(i) ? int(required++) : parent[parent[i]];
    if (withStats && capacity < required)
        return Status::InsufficientCapacity;
    if (withStats)
        std::fill_n(stats, required, Component{});
    std::size_t next = 0;
    for (int y = 0; y < a.height; y++) {
        auto row = reinterpret_cast<std::int32_t*>(data + y * labels.stride);
        auto put = [&](int l, int end, int id) {
            if (l >= end)
                return;
            std::fill(row + l, row + end, id);
            if (!withStats)
                return;
            auto& c = stats[id];
            if (!c.pixels)
                c.box = {l, y, end - l, 1};
            else {
                int maxX = std::max(c.box.x + c.box.width, end);
                c.box.x = std::min(l, c.box.x);
                c.box.width = maxX - c.box.x;
                c.box.height = y - c.box.y + 1;
            }
            c.pixels += end - l;
            c.centroid.x += double(l + end - 1) * (end - l) * 0.5;
            c.centroid.y += double(y) * (end - l);
        };
        int x = 0;
        while (next < runs.size() && runs[next].y == y) {
            auto r = runs[next++];
            put(x, r.x, 0);
            put(r.x, r.end, parent[r.id]);
            x = r.end;
        }
        put(x, a.width, 0);
    }
    if (withStats)
        for (std::size_t i = 0; i < required; i++) {
            auto& c = stats[i];
            if (c.pixels) {
                c.centroid.x /= c.pixels;
                c.centroid.y /= c.pixels;
            }
        }
    return ok;
} catch (...) {
    return Status::AllocationFailed;
}
} // namespace
Status connectedComponentsWithStats(ConstImageView a, LabelView d, Component* out, std::size_t capacity,
                                    std::size_t& n, Workspace& w, int connectivity) noexcept {
    return components(a, d, out, capacity, n, w, connectivity, true);
}
Status connectedComponents(ConstImageView a, LabelView d, std::size_t& n, Workspace& w,
                           int connectivity) noexcept {
    return components(a, d, nullptr, 0, n, w, connectivity, false);
}
} // namespace hc_cv
