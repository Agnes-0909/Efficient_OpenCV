// Compare OpenCV and both v8 call patterns on the same inputs.
#include "support.h"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <functional>
using namespace std;
using Action = function<void()>;
constexpr int W = 2448, H = 2048;
constexpr double area = 20, eps = .5;
struct Expected {
    cv::Rect box;
    double area;
    vector<cv::Point> points;
};
int main(int argc, char** argv) try {
    CHECK(argc == 3);
    int n = stoi(argv[2]);
    CHECK(n > 0 && n % 2 == 1);
    cv::setNumThreads(1);
    cv::Mat y, uv, bgr, hsv, raw, tmp, work, filtered, large, reference;
    input(argv[1], W, H, y, uv);
    auto frame = nv(y, uv);
    cv::cvtColorTwoPlane(y, uv, bgr, cv::COLOR_YUV2BGR_NV12);
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    referenceRange(hsv, raw, tmp);
    hc::Workspace ws;
    hc::ColorLUT lut;
    check(ws.prepare(W, H, 1, true));
    check(lut.build(rules));
    hc::PolygonOptions opt{eps, area};
    vector<hc::Polygon> rings(80000);
    vector<hc::Point> points(800000);
    hc::PolygonBuffer out{rings.data(), rings.size(), points.data(), points.size()};
    vector<Expected> expected(rings.size());
    vector<vector<cv::Point>> contours;
    size_t used = 0;
    auto oracle = [&](const cv::Mat& src) {
        cv::morphologyEx(src, work, cv::MORPH_CLOSE, crossKernel);
        cv::morphologyEx(work, filtered, cv::MORPH_OPEN, crossKernel);
        if (src.size() != y.size())
            cv::resize(filtered, large, y.size(), 0, 0, cv::INTER_NEAREST);
        cv::findContours(src.size() == y.size() ? filtered : large, contours, cv::RETR_EXTERNAL,
                         cv::CHAIN_APPROX_SIMPLE);
        used = 0;
        for (auto it = contours.rbegin(); it != contours.rend(); ++it) {
            auto a = cv::contourArea(*it);
            if (a < area)
                continue;
            auto& v = expected.at(used);
            cv::approxPolyDP(*it, v.points, eps, true);
            if (v.points.size() < 3 || cv::contourArea(v.points) == 0)
                continue;
            v.area = a;
            v.box = cv::boundingRect(*it);
            ++used;
        }
    };
    auto verify = [&] {
        CHECK(out.size == used);
        size_t offset = 0;
        for (size_t i = 0; i < used; ++i) {
            auto& a = expected[i];
            auto& r = rings[i];
            CHECK(r.class_id == 1 && r.parent == -1 && !r.hole && r.area == a.area);
            CHECK(cv::Rect(r.box.x, r.box.y, r.box.width, r.box.height) == a.box);
            CHECK(r.offset == offset && r.count == a.points.size());
            for (auto pt : a.points) {
                auto p = points.at(offset++);
                CHECK(pt == cv::Point(p.x, p.y));
            }
        }
        CHECK(offset == out.point_size);
    };
    cout << fixed << setprecision(6)
         << "id,n,source_pixels,positive_pixels,rings,points,opencv_ms,split_ms,fused_ms,intermediate_"
            "bytes"
         << endl;
    auto measure = [&](const string& id, const cv::Mat& source, size_t saved, Action cvPath,
                       Action split, Action fused) {
        vector<Action> paths{cvPath, split, fused};
        cvPath();
        split();
        verify();
        fused();
        verify();
        vector<vector<double>> samples(paths.size());
        for (int round = -2; round < n; ++round) {
            for (size_t j = 0; j < paths.size(); ++j) {
                size_t i = (j + round + 2) % paths.size();
                auto t = chrono::steady_clock::now();
                paths[i]();
                double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t).count();
                if (round >= 0)
                    samples[i].push_back(ms);
            }
        }
        verify();
        cout << id << "," << n << "," << source.total() << "," << cv::countNonZero(source) << ","
             << used << "," << out.point_size;
        for (auto& a : samples) {
            sort(a.begin(), a.end());
            cout << "," << a[n / 2];
        }
        cout << "," << saved << endl;
    };
#define DIRECT(operation) [&] { check(operation); }
    cv::Mat small(y.size(), CV_8U), clean(y.size(), CV_8U), converted;
    auto polygon = [&] { check(hc::maskToPolygons(view(clean), out, ws, opt)); };
    auto close = [&] {
        check(hc::binaryCloseOpen3x3(view(small), view(clean), ws));
        polygon();
    };
    auto fromBgr = [&](const cv::Mat& src) {
        cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);
        referenceRange(hsv, reference, tmp);
        oracle(reference);
    };
    measure(
        "nv12", raw, raw.total(),
        [&] {
            cv::cvtColorTwoPlane(y, uv, converted, cv::COLOR_YUV2BGR_NV12);
            fromBgr(converted);
        },
        [&] {
            check(hc::nv12ToMaskCloseOpen3x3(frame, view(clean), lut, ws));
            polygon();
        },
        DIRECT(hc::nv12CloseOpenToPolygons(frame, lut, out, ws, opt)));
    measure(
        "bgr", raw, 2 * raw.total(), [&] { fromBgr(bgr); },
        [&] {
            check(hc::bgrToMask(view(bgr), view(small), rules));
            close();
        },
        DIRECT(hc::bgrCloseOpenToPolygons(view(bgr), rules, out, ws, opt)));
    for (string scene : {"photo", "sparse", "dense"}) {
        cv::Mat mask = raw.clone();
        // Keep every 16th 32-row strip for the sparse scene. In the dense
        // scene fill 3/4 of each strip, retaining the remaining photo data.
        if (scene != "photo")
            for (int row = 0; row < H; row++) {
                if (scene == "sparse" && (row / 32) % 16)
                    mask.row(row).setTo(0);
                if (scene == "dense" && row % 32 < 24)
                    mask.row(row).setTo(255);
            }
        measure(
            scene, mask, mask.total(), [&] { oracle(mask); },
            [&] {
                check(hc::binaryCloseOpen3x3(view(mask), view(clean), ws));
                polygon();
            },
            DIRECT(hc::binaryCloseOpenToPolygons(view(mask), out, ws, opt)));
    }
    for (int factor : {1, 4}) {
        cv::Mat base;
        cv::resize(raw, base, {W / factor, H / factor}, 0, 0, cv::INTER_NEAREST);
        small.create(base.size(), CV_8U);
        clean.create(base.size(), CV_8U);
        for (bool fp : {false, true}) {
            cv::Mat score;
            base.convertTo(score, fp ? CV_32F : CV_8S, 2. / 255, -1);
            hc::TensorView tensor{score.data,
                                  score.cols,
                                  score.rows,
                                  1,
                                  fp ? hc::ScalarType::F32 : hc::ScalarType::S8,
                                  hc::Layout::NCHW};
            measure(
                string(fp ? "f32_" : "s8_") + to_string(factor) + "x", base, 2 * base.total(),
                [&] {
                    cv::compare(score, 0, reference, cv::CMP_GT);
                    oracle(reference);
                },
                [&] {
                    check(hc::thresholdToMask(tensor, view(small), 0, ws));
                    check(hc::binaryCloseOpen3x3(view(small), view(clean), ws));
                    if (factor == 1)
                        polygon();
                    else
                        check(hc::resizeMaskToPolygons(view(clean), W, H, out, ws, opt));
                },
                DIRECT(hc::thresholdCloseOpenToPolygons(tensor, 0, W, H, out, ws, opt)));
        }
    }
    cerr << "PASS OpenCV " << CV_VERSION
         << " threads=1 2448x2048, external rings, boxes, original areas, all vertices" << endl;
    return 0;
} catch (const exception& e) {
    cerr << e.what() << endl;
    return 1;
}
