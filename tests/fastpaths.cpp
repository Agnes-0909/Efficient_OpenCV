// Corner cases for the vector loops, their tails and padded image views.
#include "hc_cv.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace hc_cv;
#define REQUIRE(e)                                                                                     \
    do {                                                                                               \
        if (!(e))                                                                                      \
            throw std::runtime_error(#e);                                                              \
    } while (0)

static void gray() {
    for (int from : {34, 41})
        for (int to : {34, 43}) {
            std::vector<u8> y(from * 8), uv(36 * 4), out(to * 8, 239);
            for (int i = 0; i < from * 8; ++i)
                y[i] = i % 233;
            NV12View nv{y.data(), uv.data(), 34, 8, std::size_t(from), 36};
            REQUIRE(cvtColor(nv, {out.data(), 34, 8, std::size_t(to)}, ColorCode::NV122GRAY) ==
                    Status::Ok);
            for (int j = 0; j < 8; ++j)
                for (int i = 0; i < to; ++i)
                    REQUIRE(out[j * to + i] == (i < 34 ? y[j * from + i] : 239));
            REQUIRE(cvtColor(nv, {y.data(), 34, 8, std::size_t(from)}, ColorCode::NV122GRAY) ==
                    Status::InvalidArgument);
        }
}
static void perspective() {
    Point in[19];
    PointF out[19];
    for (int i = 0; i < 19; ++i)
        in[i] = {i - 9, i % 7};
    double m[] = {3, 2, 1, -1, 2, 4, 1, 0, 12};
    for (int n = 1; n <= 19; ++n) {
        REQUIRE(perspectiveTransform({in, std::size_t(n)}, out, m) == Status::Ok);
        for (int i = 0; i < n; ++i) {
            auto p = in[i];
            REQUIRE(std::abs(out[i].x - (3. * p.x + 2. * p.y + 1) / (p.x + 12)) < 1e-13);
            REQUIRE(std::abs(out[i].y - (-p.x + 2. * p.y + 4) / (p.x + 12)) < 1e-13);
        }
    }
    for (auto p : in) {
        m[8] = -p.x;
        REQUIRE(perspectiveTransform({in, 19}, out, m) == Status::InvalidArgument);
    }
    m[8] = 12;
    m[0] = std::numeric_limits<double>::max();
    REQUIRE(perspectiveTransform({in, 19}, out, m) == Status::InvalidArgument);
    m[0] = 3;
    m[6] = std::numeric_limits<double>::max();
    REQUIRE(perspectiveTransform({in, 19}, out, m) == Status::InvalidArgument);
    // A finite non-zero denominator is valid even when its reciprocal overflows.
    double tiny = std::numeric_limits<double>::denorm_min();
    double small[] = {tiny, 0, 0, 0, tiny, 0, 0, 0, tiny};
    REQUIRE(perspectiveTransform({in, 19}, out, small) == Status::Ok);
    for (int i = 0; i < 19; ++i)
        REQUIRE(out[i].x == in[i].x && out[i].y == in[i].y);
}
static void scores() {
    constexpr int w = 145, h = 3, pitch = w + 4, plane = h * pitch + 5;
    Workspace ws;
    REQUIRE(ws.prepare(w, h) == Status::Ok);
    std::vector<u8> data(8 * plane), out(h * pitch, 253);
    ImageView dst{out.data(), w, h, pitch};
    for (auto t : {ScalarType::S8, ScalarType::U8}) {
        TensorView a{data.data(), w, h, 8, t, Layout::NCHW, pitch, plane};
        for (int i = 0; i < plane; ++i) {
            for (int c = 0; c < 8; ++c)
                data[c * plane + i] = t == ScalarType::S8 ? 128 : 0;
            data[i % 8 * plane + i] = data[(i + 3) % 8 * plane + i] = 125;
        }
        for (int k = -1; k < 8; ++k) {
            auto status = k < 0 ? argmax(a, dst, ws) : argmaxToMask(a, dst, k, ws);
            REQUIRE(status == Status::Ok);
            for (int i = 0; i < h * pitch; ++i) {
                int id = std::min(i % 8, (i + 3) % 8);
                REQUIRE(out[i] == (i % pitch >= w ? 253 : k < 0 ? id : 255 * (id == k)));
            }
        }
        // Different codes can tie at +infinity after FP32 dequantization.
        float scales[8];
        std::fill_n(scales, 8, std::numeric_limits<float>::max());
        a.scale = scales;
        for (int c = 0; c < 8; ++c)
            std::fill_n(data.data() + plane * c, plane, 2 + c);
        REQUIRE(argmax(a, dst, ws) == Status::Ok);
        for (int x = 0; x < w; ++x)
            REQUIRE(out[x] == 0);
        REQUIRE(argmaxToMask(a, dst, 0, ws) == Status::Ok);
        for (int x = 0; x < w; ++x)
            REQUIRE(out[x] == 255);
    }
}
static void fusedColors() {
    constexpr int w = 257, h = 7;
    std::vector<u8> pixels((w * 3 + 5) * h), out((w + 4) * h, 97);
    for (std::size_t i = 0; i < pixels.size(); ++i)
        pixels[i] = u8(i * 71 + i / 19);
    ConstImageView src{pixels.data(), w, h, w * 3 + 5, 3};
    ImageView dst{out.data(), w, h, w + 4};
    for (int t : {0, 1, 63, 119, 128, 254, 255})
        for (bool inv : {false, true}) {
            REQUIRE(bgrGrayThreshold(src, dst, t, 177, inv) == Status::Ok);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    auto p = src.data + src.stride * y + x * 3;
                    int gray = (3735 * p[0] + 19235 * p[1] + 9798 * p[2] + 16384) >> 15;
                    REQUIRE(out[y * dst.stride + x] == (((gray > t) != inv) ? 177 : 0));
                }
                REQUIRE(out[y * dst.stride + w] == 97);
            }
        }
    const Range red{{0, 200, 200}, {10, 255, 255}};
    u8 bgr[] = {0, 0, 255, 0, 255, 0, 255, 0, 0, 0, 0, 0};
    REQUIRE(bgrToMask({bgr, 4, 1, 12, 3}, {out.data(), 4, 1, 4}, {&red, 1}) == Status::Ok);
    REQUIRE(out[0] == 255 && !out[1] && !out[2] && !out[3]);
    REQUIRE(bgrToMask(src, dst, {nullptr, 0}) == Status::InvalidArgument);
    REQUIRE(bgrGrayThreshold(src, {pixels.data(), w, h, w}, 1) == Status::InvalidArgument);
}
static void crossKernel() {
    Workspace ws;
    REQUIRE(ws.prepare(2448, 9, 1) == Status::Ok);
    unsigned seed = 17;
    for (int i = 1; i <= 81; ++i) {
        int w = i == 81 ? 2448 : i, h = 1 + i % 9;
        std::size_t pitch = w + 7;
        std::vector<u8> data(pitch * h), out(data.size(), 37);
        for (auto& v : data) {
            seed = 1664525u * seed + 1013904223u;
            v = u8(seed >> 24);
        }
        auto reference = [&](const std::vector<u8>& input, bool grow) {
            std::vector<u8> target(input.size(), 37);
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    int pos = y * pitch + x;
                    u8 value = input[pos];
                    auto take = [&](u8 v) { value = grow ? std::max(value, v) : std::min(value, v); };
                    if (x)
                        take(input[pos - 1]);
                    if (x + 1 < w)
                        take(input[pos + 1]);
                    if (y)
                        take(input[pos - pitch]);
                    if (y + 1 < h)
                        take(input[pos + pitch]);
                    target[pos] = value;
                }
            return target;
        };
        ConstImageView src{data.data(), w, h, pitch};
        ImageView dst{out.data(), w, h, pitch};
        REQUIRE(erode3x3(src, dst) == Status::Ok && out == reference(data, false));
        REQUIRE(dilate3x3(src, dst) == Status::Ok && out == reference(data, true));
        auto expected = reference(reference(reference(out, false), false), true);
        REQUIRE(closeOpen3x3(src, dst, ws) == Status::Ok && out == expected);
    }
}
int main() try {
    crossKernel();
    std::cout << "PASS 81 strided erode/dilate/close-open cases including padding\n";
    fusedColors();
    gray();
    perspective();
    scores();
    std::cout << "PASS BGR threshold and rules, NV12 strides, perspective lanes and tails, "
                 "signed/unsigned ties and FP32 overflow\n";
} catch (const std::exception& e) {
    std::cerr << "FAIL " << e.what() << "\n";
    return 1;
}
