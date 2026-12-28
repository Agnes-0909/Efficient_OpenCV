// Small deterministic concurrency regression. Suitable for ThreadSanitizer.
#include "hc_cv.h"
#include <array>
#include <atomic>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace hc = hc_cv;
using namespace std;
using hc::u8;
constexpr int W = 320, H = 240, N = W * H;
static void check(hc::Status status) {
    if (status != hc::Status::Ok)
        throw runtime_error(hc::statusString(status));
}
struct Input {
    vector<u8> nv = vector<u8>(N * 3 / 2);
    vector<u8> scores = vector<u8>(N);
    vector<hc::Point> vertices;
    explicit Input(unsigned seed) {
        mt19937 rng(seed);
        for (auto& x : nv)
            x = u8(rng());
        for (auto& x : scores)
            x = u8(rng());
        for (unsigned i = 0; i < seed * 7 + 12; i++)
            vertices.push_back({int(rng() % W), int(rng() % H)});
    }
};
struct Result {
    vector<u8> a = vector<u8>(N), b = vector<u8>(N), c = vector<u8>(N), d = vector<u8>(N);
    vector<hc::Point> simplified;
    Result(const Input& f, const hc::ColorLUT& lut, hc::Workspace& ws, int i) {
        hc::NV12View nv{f.nv.data(), f.nv.data() + N, W, H, W, W};
        check(hc::nv12ToMaskCloseOpen3x3(nv, {a.data(), W, H, W}, lut, ws));
        int w = i == 0 ? W / 4 : W / (i + 1) - 1, h = H / (i + 2);
        check(hc::resize({a.data(), w, h, W}, {b.data(), W, H, W}, hc::Interpolation::Linear, ws));
        hc::TensorView scores{f.scores.data(), W, H, 1, hc::ScalarType::S8, hc::Layout::NCHW};
        check(hc::thresholdToMask(scores, {c.data(), W, H, W}, i - 2.f, ws));
        simplified.resize(f.vertices.size());
        hc::PointBuffer pts{simplified.data(), simplified.size()};
        check(hc::approxPolyDP({f.vertices.data(), f.vertices.size()}, pts, .5, ws));
        simplified.resize(pts.size);
        hc::Ring ring{simplified.data(), pts.size};
        check(hc::fillPoly({d.data(), W, H, W}, &ring, 1, 211, ws));
    }
    bool same(const Result& r) const {
        if (a != r.a || b != r.b || c != r.c || d != r.d || simplified.size() != r.simplified.size())
            return false;
        for (size_t i = 0; i < simplified.size(); i++)
            if (simplified[i].x != r.simplified[i].x || simplified[i].y != r.simplified[i].y)
                return false;
        return true;
    }
};
int main() try {
    hc::ColorLUT lut;
    hc::Range range{{35, 96, 40}, {85, 255, 255}};
    check(lut.build({&range, 1, nullptr, 0}));
    hc::Workspace reference;
    check(reference.prepare(W, H, 1, true));
    vector<Input> data;
    vector<Result> gold;
    for (int i = 0; i < 4; i++) {
        data.emplace_back(i + 1);
        gold.emplace_back(data.back(), lut, reference, i);
    }
    atomic<int> errors{0};
    array<thread, 4> callers;
    for (unsigned id = 0; id < callers.size(); id++)
        callers[id] = thread([&, id] {
            try {
                hc::Workspace ws;
                for (unsigned round = 0; round < 4; round++) {
                    check(ws.prepare(W, H, 1u << ((round + id) % 4), true));
                    for (unsigned k = 0; k < 16; k++) {
                        int i = (id + k) % 4;
                        if (!Result(data[i], lut, ws, i).same(gold[i]))
                            ++errors;
                    }
                }
            } catch (...) {
                ++errors;
            }
        });
    for (auto& t : callers)
        t.join();
    cout << "4 callers, 16 workspace initializations, 256 iterations, shared read-only LUT, errors="
         << errors.load() << endl;
    return errors ? 1 : 0;
} catch (const exception& e) {
    cerr << e.what() << endl;
    return 1;
}
