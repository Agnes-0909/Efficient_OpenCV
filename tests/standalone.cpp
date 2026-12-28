// Compile and link with just the SDK and the standard C++ library.
#include "hc_cv.h"
#include <array>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <new>
#include <vector>

namespace {
std::atomic<std::size_t> new_count{0};
}
void* operator new(std::size_t n) {
    ++new_count;
    if (void* p = std::malloc(n ? n : 1))
        return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept {
    std::free(p);
}
void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}
void* operator new[](std::size_t n) {
    return ::operator new(n);
}
void operator delete[](void* p) noexcept {
    ::operator delete(p);
}
void operator delete[](void* p, std::size_t) noexcept {
    ::operator delete(p);
}

int main() {
    using namespace hc_cv;
    constexpr int w = 2448, h = 2048;
    constexpr std::size_t stride = 2496;
    std::vector<u8> y(h * stride, 110), uv(h / 2 * stride, 128), dst(h * stride);
    for (int j = 40; j < 80; j++)
        for (int x = 100; x < 200; x++)
            y[j * stride + x] = 200;
    const Range include{{0, 0, 0}, {179, 255, 255}}, exclude{{0, 0, 0}, {179, 255, 150}};
    ColorLUT lut;
    Workspace ws;
    if (lut.build({&include, 1, &exclude, 1}) != Status::Ok || ws.prepare(w, h, 4, true) != Status::Ok)
        return 1;
    NV12View src{y.data(), uv.data(), w, h, stride, stride};
    ImageView mask{dst.data(), w, h, stride};
    std::array<Contour, 2> items{};
    std::size_t size = 0;
    auto frame = [&] {
        if (nv12ToMaskCloseOpen3x3(src, mask, lut, ws) != Status::Ok)
            return false;
        if (externalContourStats(mask, items.data(), items.size(), size, ws) != Status::Ok)
            return false;
        Rect r = items[0].box;
        return size == 1 && r.x == 100 && r.y == 40 && r.width == 100 && r.height == 40;
    };
    if (!frame())
        return 2;
    const auto start = new_count.load();
    for (int i = 0; i < 100; i++)
        if (!frame())
            return 3;
    const auto calls = new_count.load() - start;
    std::cout << "2448x2048, 100 frames, 4 threads, fused + contour statistics, operator new calls = "
              << calls << "\n";
    if (calls)
        return 4;
    Polygon polygons[4];
    Point points[32];
    PolygonBuffer output{polygons, 4, points, 32};
    auto extract = [&] {
        return maskToPolygons(mask, output, ws) == Status::Ok && output.size == 1 &&
               output.point_size >= 4 && labelMapToPolygons(mask, output, ws) == Status::Ok &&
               output.size == 1 && polygons[0].class_id == 255;
    };
    if (!extract())
        return 5;
    const auto before = new_count.load();
    for (int i = 0; i < 100; i++)
        if (!extract())
            return 6;
    auto extra = new_count.load() - before;
    std::cout << "2448x2048, 100 repeated masks + labels, 4 threads, polygon operator new calls = "
              << extra << "\n";
    return extra ? 7 : 0;
}
