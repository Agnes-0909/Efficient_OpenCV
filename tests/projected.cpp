// Compare every vertex and all metadata with materialized nearest-neighbor resize.
#include "rules.h"
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using namespace hc_cv;
using namespace std;
static void check(bool good) {
    if (!good)
        throw runtime_error("polygon projection mismatch");
}
static void check(Status s) {
    if (s != Status::Ok)
        throw runtime_error(statusString(s));
}
struct Output {
    vector<Polygon> rings;
    vector<Point> points;
    PolygonBuffer result;
    explicit Output(size_t n)
        : rings(n), points(4 * n), result{rings.data(), rings.size(), points.data(), points.size()} {}
    void compare(const Output& other) const {
        const auto& rhs = other.result;
        check(result.size == rhs.size && result.point_size == rhs.point_size);
        for (size_t i = 0; i < result.size; i++) {
            auto a = rings[i], b = other.rings[i];
            check(a.offset == b.offset && a.count == b.count && a.area == b.area &&
                  a.parent == b.parent && a.hole == b.hole && a.class_id == b.class_id &&
                  a.box.x == b.box.x && a.box.y == b.box.y && a.box.width == b.box.width &&
                  a.box.height == b.box.height);
        }
        for (size_t i = 0; i < result.point_size; i++)
            check(points[i].x == other.points[i].x && points[i].y == other.points[i].y);
    }
};
// An independently constructed label map includes ties, holes and nested
// classes. Catch tile-boundary gaps, wrong plane offsets and double projection.
static void fromScores(Workspace& ws, Output& ref, Output& got) {
    int cases = 0;
    for (auto layout : {Layout::NCHW, Layout::NHWC})
        for (auto type : {ScalarType::S8, ScalarType::U8, ScalarType::F16, ScalarType::F32})
            for (int w : {17, 83, 287}) {
                constexpr int h = 75, classes = 4;
                const bool planar = layout == Layout::NCHW;
                int bytes = type == ScalarType::F16 ? 2 : type == ScalarType::F32 ? 4 : 1;
                size_t row = std::size_t(w) * bytes * (planar ? 1 : classes) + 3, plane = h * row + 7;
                vector<u8> data(1 + plane * (planar ? classes : 1), 127), labels(w * h);
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        int id = (x / 11 + y / 13) % 4;
                        if (x < 16 && y < 16)
                            id = 1 + (x >= 3 && x < 13 && y >= 3 && y < 13);
                        if (y == 13)
                            id = 0; // all channels tie
                        labels[y * w + x] = id;
                        for (int c = 0; c < classes; ++c) {
                            auto dst = data.data() + 1 + y * row +
                                       (planar ? c * plane + x * bytes : (classes * x + c) * bytes);
                            bool win = y != 13 && c == id;
                            if (bytes == 1)
                                *dst = win ? 7 : 0;
                            if (bytes == 2) {
                                uint16_t value = win ? 0x3c00 : 0;
                                std::memcpy(dst, &value, 2);
                            }
                            if (bytes == 4) {
                                float v = win ? 1.f : 0.f;
                                std::memcpy(dst, &v, 4);
                            }
                        }
                    }
                float scales[] = {1, 2, 3, 4};
                TensorView t{data.data() + 1,
                             w,
                             h,
                             classes,
                             type,
                             layout,
                             row,
                             planar ? plane : 0,
                             bytes == 1 ? scales : nullptr};
                ConstImageView map{labels.data(), w, h, size_t(w)};
                for (int height : {23, 75, 137, 200})
                    for (auto mode : {Retrieval::External, Retrieval::Tree}) {
                        int width = height == 75 && w <= 200 ? w : 171;
                        PolygonOptions opt{height == 75 ? 0. : .5, 2, mode, height == 137 ? -1 : 0};
                        check(resizeLabelMapToPolygons(map, width, height, ref.result, ws, opt));
                        check(argmaxToPolygons(t, width, height, got.result, ws, opt));
                        ref.compare(got);
                        PolygonBuffer sizes{};
                        check(argmaxToPolygons(t, width, height, sizes, ws, opt) ==
                              Status::InsufficientCapacity);
                        check(sizes.size == ref.result.size &&
                              sizes.point_size == ref.result.point_size);
                        ++cases;
                    }
                check(argmaxToPolygons(t, 201, 8, got.result, ws) == Status::InsufficientCapacity);
                t.row_stride = 1;
                check(argmaxToPolygons(t, 71, 8, got.result, ws) == Status::InvalidArgument);
            }
    // Even the full row pool may be narrower than one source row.
    Workspace narrow;
    check(narrow.prepare(8, 4, 1, false));
    vector<u8> wide(833 * 4 * 2, 0);
    for (int i = 1; i < int(wide.size()); i += 2)
        wide[i] = 1;
    TensorView in{wide.data(), 833, 4, 2, ScalarType::U8, Layout::NHWC};
    check(argmaxToPolygons(in, 8, 4, got.result, narrow, {0}));
    check(got.result.size == 1 && got.rings[0].class_id == 1 && got.rings[0].area == 21 &&
          got.result.point_size == 4);
    cout << "PASS " << cases
         << " argmaxToPolygons cases, 4 dtypes, 2 layouts, strides, ties, capacity, tree and projection"
         << endl;
}
// Compare against an independently generated mask including signed zeros,
// strict ties, padding, word boundaries and projected disappearing intervals.
static void thresholdCases(Workspace& ws, Output& ref, Output& got) {
    int cases = 0;
    for (int w : {1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 199, 845})
        for (auto type : {ScalarType::U8, ScalarType::S8, ScalarType::F16, ScalarType::F32})
            for (int test : {-1, 0, 1}) {
                int h = 19, bytes = type == ScalarType::F32 ? 4 : type == ScalarType::F16 ? 2 : 1;
                std::size_t pitch = w * bytes + 7;
                vector<u8> scores(h * pitch + 1, 77), mask(w * h);
                float scale = .25f;
                int zero = type == ScalarType::S8 ? -13 : 114;
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        int value = ((x / 5 + y / 4) % 3) - 1;
                        if (y == 1 || y == 8 || x == 63 || x == 64 || x == 128)
                            value = 1;
                        mask[y * w + x] = (value > test) ? 255 : 0;
                        auto p = scores.data() + 1 + y * pitch + x * bytes;
                        if (bytes == 1)
                            *p = u8(4 * value + zero);
                        else if (bytes == 2) {
                            uint16_t v = value < 0 ? 0xbc00 : value > 0 ? 0x3c00 : (x & 1) * 0x8000;
                            memcpy(p, &v, 2);
                        } else {
                            float v = value;
                            memcpy(p, &v, 4);
                        }
                    }
                TensorView input{scores.data() + 1,
                                 w,
                                 h,
                                 1,
                                 type,
                                 Layout::NHWC,
                                 pitch,
                                 0,
                                 bytes == 1 ? &scale : nullptr,
                                 bytes == 1 ? &zero : nullptr};
                for (auto mode : {Retrieval::Tree, Retrieval::External}) {
                    int width = w <= 200 && test == 0 ? w : 151, height = test < 0   ? 13
                                                                          : test > 0 ? 19
                                                                                     : 91;
                    PolygonOptions opt{.5, 0, mode};
                    check(resizeMaskToPolygons({mask.data(), w, h, size_t(w)}, width, height,
                                               ref.result, ws, opt));
                    check(thresholdToPolygons(input, float(test), width, height, got.result, ws, opt));
                    ref.compare(got);
                    PolygonBuffer sizes{};
                    auto status =
                        thresholdToPolygons(input, float(test), width, height, sizes, ws, opt);
                    check(status == (ref.result.size ? Status::InsufficientCapacity : Status::Ok));
                    check(sizes.size == ref.result.size && sizes.point_size == ref.result.point_size);
                    ++cases;
                }
                if (w <= 200) {
                    PolygonOptions opt{.5, 0, Retrieval::External};
                    check(resizeMaskToPolygons({mask.data(), w, h, size_t(w)}, w, h, ref.result, ws,
                                               opt));
                    check(thresholdToPolygons(input, float(test), w, h, got.result, ws, opt));
                    ref.compare(got);
                    ++cases;
                }
                input.channels = 2;
                check(thresholdToMask(input, {mask.data(), w, h, size_t(w)}, 0, ws) ==
                      Status::InvalidArgument);
                check(thresholdToPolygons(input, 1, 11, 11, got.result, ws) == Status::InvalidArgument);
            }
    // More runs than fit the prepared table. Disconnected 3x3 squares
    // survive area filtering, allowing us to check the fallback output.
    constexpr int size = 199;
    vector<u8> dense(size * size);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x)
            dense[y * size + x] = (x % 4 < 3 && y % 4 < 3) ? 255 : 0;
    TensorView input{dense.data(), size, size, 1, ScalarType::U8, Layout::NCHW};
    check(resizeMaskToPolygons({dense.data(), size, size, size}, size, size, ref.result, ws));
    check(thresholdToPolygons(input, 127, size, size, got.result, ws));
    ref.compare(got);
    ++cases;
    cout << "PASS " << cases << " thresholdToPolygons, 4 dtypes, exact metadata and coordinates"
         << endl;
}
// Independent cross kernel, including image boundaries. Exercise the packed
// producer across word boundaries, stripe seams and projection to smaller grids.
static void cleaned(Workspace& ws, Output& ref, Output& got) {
    mt19937 rnd(84);
    ColorLUT lut, missing;
    check(lut.build(rules));
    int count = 0;
    for (int w : {1, 2, 7, 16, 30, 32, 62, 63, 64, 65, 66, 126, 128, 130, 198, 199}) {
        for (int h : {1, 2, 5, 10, 67, 134}) {
            size_t pitch = w + 7;
            vector<u8> src(pitch * h), chroma(pitch * h), raw(pitch * h, 71), dst(pitch * h, 83);
            auto clean = [&] {
                auto in = raw;
                for (bool grow : {true, false, false, true}) {
                    for (int y = 0; y < h; ++y)
                        for (int x = 0; x < w; ++x) {
                            auto pos = y * pitch + x;
                            u8 v = in[pos];
                            auto op = [&](size_t k) { v = grow ? max(v, in[k]) : min(v, in[k]); };
                            if (y)
                                op(pos - pitch);
                            if (x)
                                op(pos - 1);
                            if (y + 1 < h)
                                op(pos + pitch);
                            if (x + 1 < w)
                                op(pos + 1);
                            dst[pos] = v;
                        }
                    in = dst;
                }
            };
            auto compare = [&](int W, int H, auto call) {
                for (auto mode : {Retrieval::External, Retrieval::Tree}) {
                    PolygonOptions opt{count % 3 ? .5 : 0., count % 4 ? 0. : 3., mode};
                    check(resizeMaskToPolygons({dst.data(), w, h, pitch}, W, H, ref.result, ws, opt));
                    check(call(got.result, opt));
                    ref.compare(got);
                    PolygonBuffer sizes{};
                    check(call(sizes, opt) ==
                          (ref.result.size ? Status::InsufficientCapacity : Status::Ok));
                    check(sizes.size == ref.result.size && sizes.point_size == ref.result.point_size);
                    ++count;
                }
            };
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    auto pos = y * pitch + x;
                    bool set = ((x / 9 + y / 11) % 3 == 0) ^ (rnd() % 29 == 1);
                    src[pos] = set ? 151 : 123;
                    raw[pos] = set ? 255 : 0;
                }
            clean();
            ConstImageView a{raw.data(), w, h, pitch};
            compare(w, h, [&](PolygonBuffer& out, PolygonOptions opt) {
                return binaryCloseOpenToPolygons(a, out, ws, opt);
            });
            TensorView t{src.data(), w, h, 1, ScalarType::U8, Layout::NHWC, pitch};
            for (auto size : {Point{w, h}, Point{177, 169}, Point{13, 7}})
                compare(size.x, size.y, [&](PolygonBuffer& out, PolygonOptions opt) {
                    return thresholdCloseOpenToPolygons(t, 123, size.x, size.y, out, ws, opt);
                });
            vector<u8> pixels(h * 3 * pitch);
            for (auto& v : pixels)
                v = u8(rnd());
            ConstImageView bgr{pixels.data(), w, h, 3 * pitch, 3};
            const Range blue{{90, 30, 4}, {145, 225, 255}};
            for (auto selection : {rules, Rules{&blue, 1}}) {
                check(bgrToMask(bgr, {raw.data(), w, h, pitch}, selection));
                clean();
                compare(w, h, [&](PolygonBuffer& out, PolygonOptions opt) {
                    return bgrCloseOpenToPolygons(bgr, selection, out, ws, opt);
                });
            }
            if (w % 2 || h % 2)
                continue;
            for (int y = 0; y < h / 2; ++y)
                for (int x = 0; x < w; x += 2) {
                    bool green = (x / 12 + y / 13) % 3 && rnd() % 19;
                    chroma[y * pitch + x] = green ? 85 : 128;
                    chroma[y * pitch + x + 1] = green ? 76 : 128;
                }
            NV12View nv{src.data(), chroma.data(), w, h, pitch, pitch};
            check(nv12ToMask(nv, {raw.data(), w, h, pitch}, lut));
            clean();
            check(nv12CloseOpenToPolygons(nv, missing, got.result, ws) == Status::NotReady);
            compare(w, h, [&](PolygonBuffer& out, PolygonOptions opt) {
                return nv12CloseOpenToPolygons(nv, lut, out, ws, opt);
            });
        }
    }
    // Alternating long all-zero and all-one bands, interrupted by isolated
    // edge pixels. Verify both neutral border handling and cached-row reuse.
    for (int w : {1, 15, 64, 65, 125, 199}) {
        constexpr int h = 194;
        vector<u8> raw(w * h), dst(w * h);
        vector<float> scores(w * h);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                bool set = ((y / 21) % 2) ^ ((y % 17 == 0) && (x % 63 == 0 || x == w - 1));
                raw[y * w + x] = set ? 255 : 0;
                scores[y * w + x] = set ? 1.f : -1.f;
            }
        ConstImageView a{raw.data(), w, h, size_t(w)};
        check(closeOpen3x3(a, {dst.data(), w, h, size_t(w)}, ws));
        TensorView t{scores.data(), w, h, 1, ScalarType::F32, Layout::NCHW};
        for (auto mode : {Retrieval::External, Retrieval::Tree}) {
            PolygonOptions opt{0, 0, mode};
            check(maskToPolygons({dst.data(), w, h, size_t(w)}, ref.result, ws, opt));
            check(binaryCloseOpenToPolygons(a, got.result, ws, opt));
            ref.compare(got);
            check(thresholdCloseOpenToPolygons(t, 0, w, h, got.result, ws, opt));
            ref.compare(got);
            count += 2;
        }
    }
    Workspace narrow;
    check(narrow.prepare(7, 4, 1));
    vector<u8> wide(8193 * 13, 255);
    TensorView t{wide.data(), 8193, 13, 1, ScalarType::U8, Layout::NCHW};
    check(thresholdCloseOpenToPolygons(t, 0, 7, 4, got.result, narrow));
    check(got.result.size == 1 && got.result.point_size == 4 && got.rings[0].area == 18);
    t.channels = 2;
    check(thresholdCloseOpenToPolygons(t, 0, 7, 4, got.result, narrow) == Status::InvalidArgument);
    cout << "PASS " << count
         << " closed/opened binary, tensor, BGR and NV12 polygon paths, strides, hierarchy and capacity"
         << endl;
}
// Compare two-step and projected extraction at equal destination geometry.
static void benchmark(const char* path) {
    constexpr int W = 2448, H = 2048, N = W * H, w = W / 4, h = H / 4;
    vector<u8> nv(N * 3 / 2), full(N), low(w * h);
    ifstream file(path, ios::binary);
    check(bool(file.read(reinterpret_cast<char*>(nv.data()), nv.size())));
    Workspace ws;
    check(ws.prepare(W, H, 1, true));
    ImageView big{full.data(), W, H, W}, small{low.data(), w, h, w};
    ColorLUT lut;
    check(lut.build(rules));
    check(nv12ToMaskCloseOpen3x3({nv.data(), nv.data() + N, W, H, W, W}, big, lut, ws));
    check(resize(big, small, Interpolation::Nearest, ws));
    Output old(w * h / 2), now(w * h / 2);
    cout << "input,mode,threads,n,rings,vertices,two_steps_ms,projected_ms,speedup" << endl;
    for (bool binary : {true, false}) {
        if (!binary) {
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    if (low[y * w + x])
                        low[y * w + x] = 1 + ((x / 47 + 3 * (y / 53)) % 7);
        }
        for (auto mode : {Retrieval::External, Retrieval::Tree}) {
            PolygonOptions opt{.5, 20, mode};
            vector<double> samples[2];
            auto measure = [&](int k, int iteration) {
                auto start = chrono::steady_clock::now();
                if (k == 0) {
                    check(resize(small, big, Interpolation::Nearest, ws));
                    check((binary ? maskToPolygons : labelMapToPolygons)(big, old.result, ws, opt));
                } else
                    check((binary ? resizeMaskToPolygons
                                  : resizeLabelMapToPolygons)(small, W, H, now.result, ws, opt));
                auto elapsed =
                    chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
                if (iteration >= 0)
                    samples[k].push_back(elapsed);
            };
            for (int i = -2; i < 5; i++) {
                measure(i & 1, i);
                measure(1 - (i & 1), i);
                old.compare(now);
            }
            for (auto& series : samples)
                sort(series.begin(), series.end());
            cout << fixed << setprecision(6) << (binary ? "mask" : "labels7") << ","
                 << (mode == Retrieval::External ? "external" : "tree") << ",1,5," << old.result.size
                 << "," << old.result.point_size << "," << samples[0][2] << "," << samples[1][2] << ","
                 << samples[0][2] / samples[1][2] << endl;
        }
    }
}
int main(int argc, char** argv) try {
    const bool two = argc == 2 && string(argv[1]) == "--two";
    if (argc == 2 && !two) {
        benchmark(argv[1]);
        return 0;
    }
    mt19937 rng(23486);
    Output old(200 * 200), now(200 * 200);
    Workspace ws;
    check(ws.prepare(200, 200, two ? 2 : 1, true));
    fromScores(ws, old, now);
    thresholdCases(ws, old, now);
    cleaned(ws, old, now);
    int cases = 0;
    for (int i = 0; i < 640; i++) {
        int w = 1 + rng() % 31, h = 1 + rng() % 27;
        int dw = 1 + rng() % 90, dh = 1 + rng() % 111;
        if (i % 5 == 0) {
            dw = w * 4;
            dh = h * 4;
        }
        if (i % 5 == 1) {
            dw = w * 2;
            dh = h * 2;
        }
        if (i % 5 == 2) {
            dw = 1 + rng() % w;
            dh = 1 + rng() % h;
        }
        if (i % 5 == 3) {
            dw = w * 3 + 1;
            dh = h * 5 + 1;
        }
        size_t stride = w + 7;
        vector<u8> data(h * stride, 123), image(dw * dh);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                auto& b = data[y * stride + x];
                b = u8(rng() % 4);
                if (i % 7 == 0)
                    b = b < 3 ? 0 : 255;
                if (i % 11 == 0)
                    b = u8(min({x, y, w - x - 1, h - y - 1}) % 3);
                if (i % 13 == 0)
                    b = (x + y) & 1;
                if (i % 17 == 0)
                    b = 1;
            }
        ConstImageView src{data.data(), w, h, stride};
        ImageView dst{image.data(), dw, dh, size_t(dw)};
        check(resize(src, dst, Interpolation::Nearest, ws));
        for (bool binary : {false, true})
            for (auto mode : {Retrieval::External, Retrieval::Tree}) {
                auto direct = binary ? maskToPolygons : labelMapToPolygons;
                auto projected = binary ? resizeMaskToPolygons : resizeLabelMapToPolygons;
                PolygonOptions opt{i % 3 == 0 ? 0. : (i % 3 == 1 ? .5 : .025), double(i % 5), mode,
                                   i % 3 - 1, i % 3 == 2};
                check(direct(dst, old.result, ws, opt));
                check(projected(src, dw, dh, now.result, ws, opt));
                try {
                    old.compare(now);
                } catch (...) {
                    cerr << "case " << i << " binary " << binary << " tree "
                         << (mode == Retrieval::Tree) << " src " << w << "x" << h << " dst " << dw
                         << "x" << dh << endl;
                    throw;
                }
                if (i % 8 == 0) {
                    PolygonBuffer sizes{};
                    auto s = projected(src, dw, dh, sizes, ws, opt);
                    check(s == (old.result.size ? Status::InsufficientCapacity : Status::Ok));
                    check(sizes.size == old.result.size && sizes.point_size == old.result.point_size);
                }
                cases++;
            }
    }
    u8 white = 255;
    check(resizeMaskToPolygons({&white, 1, 1, 1}, 0, 1, now.result, ws) == Status::InvalidArgument);
    check(resizeLabelMapToPolygons({&white, 1, 1, 1}, 201, 1, now.result, ws) ==
          Status::InsufficientCapacity);
    cout << "PASS " << cases
         << " exact projected polygons, both retrieval modes, strided, nearest up/down, capacity"
         << endl;
    return 0;
} catch (const exception& e) {
    cerr << e.what() << endl;
    return 1;
}
