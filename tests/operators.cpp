// One-thread paired measurements. No timers around input preparation or checks.
#include "support.h"
#include <algorithm>
#include <chrono>
#include <functional>
#include <iomanip>
#include <numeric>
using namespace std;
using Path = vector<cv::Point>;
using Paths = vector<Path>;
constexpr int W = 2448, H = 2048;
constexpr double eps = .5, areaLimit = 20;
struct Runner {
    int n;
    void operator()(const string& name, const function<void()>& cvRun,
                    const function<void()>& hcRun) const {
        vector<double> a, b;
        auto measure = [](const function<void()>& f) {
            auto start = chrono::steady_clock::now();
            f();
            return chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
        };
        for (int i = -2; i < n; i++) {
            double t1, t2;
            if (i % 2) {
                t1 = measure(cvRun);
                t2 = measure(hcRun);
            } else {
                t2 = measure(hcRun);
                t1 = measure(cvRun);
            }
            if (i >= 0) {
                a.push_back(t1);
                b.push_back(t2);
            }
        }
        sort(a.begin(), a.end());
        sort(b.begin(), b.end());
        cout << name << "," << n << "," << a[n / 2] << "," << b[n / 2] << "," << a[n / 2] / b[n / 2]
             << endl;
    }
};
struct Input {
    cv::Mat y, uv, bgr, hsv, raw, mask;
    hc::Workspace ws;
    hc::ColorLUT lut;
    explicit Input(const string& path) {
        input(path, W, H, y, uv);
        cv::cvtColorTwoPlane(y, uv, bgr, cv::COLOR_YUV2BGR_NV12);
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
        cv::Mat tmp;
        referenceRange(hsv, raw, tmp);
        cv::morphologyEx(raw, tmp, cv::MORPH_CLOSE, crossKernel);
        cv::morphologyEx(tmp, mask, cv::MORPH_OPEN, crossKernel);
        check(ws.prepare(W, H, 1, true));
        check(lut.build(rules));
    }
};
static void images(Input& f, Runner run) {
    auto& y = f.y;
    auto& uv = f.uv;
    auto& bgr = f.bgr;
    auto& hsv = f.hsv;
    auto& raw = f.raw;
    cv::Mat a, b, scratch, work, inter1, inter2;
    const auto nv12 = nv(y, uv);
    auto pixel = [&](const string& name, int channels, auto ref, auto impl) {
        a.create(H, W, CV_MAKETYPE(CV_8U, channels));
        b.create(a.size(), a.type());
        run(name, ref, [&] { check(impl()); });
        same(a, b, name.c_str());
    };
    pixel(
        "threshold", 1, [&] { cv::threshold(y, a, 96, 255, cv::THRESH_BINARY); },
        [&] { return hc::threshold(view(y), view(b), 96); });
    pixel(
        "and", 1, [&] { cv::bitwise_and(y, raw, a); },
        [&] { return hc::bitwise_and(view(y), view(raw), view(b)); });
    pixel(
        "or", 1, [&] { cv::bitwise_or(y, raw, a); },
        [&] { return hc::bitwise_or(view(y), view(raw), view(b)); });
    pixel("not", 1, [&] { cv::bitwise_not(y, a); }, [&] { return hc::bitwise_not(view(y), view(b)); });
    size_t n1 = 0, n2 = 0;
    run(
        "countNonZero", [&] { n1 = cv::countNonZero(f.mask); },
        [&] { check(hc::countNonZero(view(f.mask), n2)); });
    CHECK(n1 == n2);
    cv::Rect box;
    hc::Rect r;
    run(
        "boxMask", [&] { box = cv::boundingRect(f.mask); },
        [&] { check(hc::boundingRect(view(f.mask), r)); });
    CHECK(box == cv::Rect(r.x, r.y, r.width, r.height));
    pixel(
        "inRange", 1, [&] { cv::inRange(hsv, scalar(positive[0].low), scalar(positive[0].high), a); },
        [&] { return hc::inRange(view(hsv), view(b), positive[0]); });
    pixel(
        "inRangeMulti", 1, [&] { referenceRange(hsv, a, scratch); },
        [&] { return hc::inRangeMulti(view(hsv), view(b), rules); });
    using Code = hc::ColorCode;
    pixel(
        "nvBgr", 3, [&] { cv::cvtColorTwoPlane(y, uv, a, cv::COLOR_YUV2BGR_NV12); },
        [&] { return hc::cvtColor(nv12, view(b), Code::NV122BGR); });
    pixel(
        "nvGray", 1, [&] { y.copyTo(a); },
        [&] { return hc::cvtColor(nv12, view(b), Code::NV122GRAY); });
    auto toHSV = [&](cv::Mat& out) {
        cv::cvtColorTwoPlane(y, uv, inter1, cv::COLOR_YUV2BGR_NV12);
        cv::cvtColor(inter1, out, cv::COLOR_BGR2HSV);
    };
    pixel("nvHsv", 3, [&] { toHSV(a); }, [&] { return hc::cvtColor(nv12, view(b), Code::NV122HSV); });
    pixel(
        "bgrHsv", 3, [&] { cv::cvtColor(bgr, a, cv::COLOR_BGR2HSV); },
        [&] { return hc::cvtColor(view(bgr), view(b), Code::BGR2HSV); });
    pixel(
        "bgrGray", 1, [&] { cv::cvtColor(bgr, a, cv::COLOR_BGR2GRAY); },
        [&] { return hc::cvtColor(view(bgr), view(b), Code::BGR2GRAY); });
    pixel(
        "grayBgr", 3, [&] { cv::cvtColor(y, a, cv::COLOR_GRAY2BGR); },
        [&] { return hc::cvtColor(view(y), view(b), Code::GRAY2BGR); });
    auto grayRef = [&] {
        cv::cvtColor(bgr, inter1, cv::COLOR_BGR2GRAY);
        cv::threshold(inter1, a, 96, 255, cv::THRESH_BINARY);
    };
    cv::Mat tmpGray(bgr.size(), CV_8U), tmpHsv(bgr.size(), CV_8UC3);
    pixel("bgrGrayThresholdSplit", 1, grayRef, [&] {
        check(hc::cvtColor(view(bgr), view(tmpGray), Code::BGR2GRAY));
        return hc::threshold(view(tmpGray), view(b), 96);
    });
    pixel("bgrGrayThreshold", 1, grayRef, [&] { return hc::bgrGrayThreshold(view(bgr), view(b), 96); });
    auto bgrRef = [&] {
        cv::cvtColor(bgr, inter1, cv::COLOR_BGR2HSV);
        referenceRange(inter1, a, scratch);
    };
    pixel("bgrToMaskSplit", 1, bgrRef, [&] {
        check(hc::cvtColor(view(bgr), view(tmpHsv), Code::BGR2HSV));
        return hc::inRangeMulti(view(tmpHsv), view(b), rules);
    });
    pixel("bgrToMask", 1, bgrRef, [&] { return hc::bgrToMask(view(bgr), view(b), rules); });
    auto cvMask = [&](cv::Mat& out) {
        toHSV(inter2);
        referenceRange(inter2, out, scratch);
    };
    auto closeOpen = [&](cv::Mat& src) {
        cv::morphologyEx(src, work, cv::MORPH_CLOSE, crossKernel);
        cv::morphologyEx(work, a, cv::MORPH_OPEN, crossKernel);
    };
    pixel("nvMask", 1, [&] { cvMask(a); }, [&] { return hc::nv12ToMask(nv12, view(b), f.lut, &f.ws); });
    cv::Mat filtered;
    pixel(
        "nvFused", 1,
        [&] {
            cvMask(filtered);
            closeOpen(filtered);
        },
        [&] { return hc::nv12ToMaskCloseOpen3x3(nv12, view(b), f.lut, f.ws); });
    pixel(
        "erode", 1, [&] { cv::erode(raw, a, crossKernel); },
        [&] { return hc::erode3x3(view(raw), view(b)); });
    pixel(
        "dilate", 1, [&] { cv::dilate(raw, a, crossKernel); },
        [&] { return hc::dilate3x3(view(raw), view(b)); });
    auto morph = [&](const char* name, int op, hc::Morph mop) {
        pixel(
            name, 1, [&] { cv::morphologyEx(raw, a, op, crossKernel); },
            [&] { return hc::morphologyEx(view(raw), view(b), mop, f.ws); });
    };
    morph("morphErode", cv::MORPH_ERODE, hc::Morph::Erode);
    morph("morphDilate", cv::MORPH_DILATE, hc::Morph::Dilate);
    morph("open", cv::MORPH_OPEN, hc::Morph::Open);
    morph("close", cv::MORPH_CLOSE, hc::Morph::Close);
    pixel(
        "closeOpen", 1, [&] { closeOpen(raw); },
        [&] { return hc::closeOpen3x3(view(raw), view(b), f.ws); });
    pixel(
        "binaryCloseOpen", 1, [&] { closeOpen(raw); },
        [&] { return hc::binaryCloseOpen3x3(view(raw), view(b), f.ws); });
    cv::RNG rng(846);
    for (auto sz : {cv::Size(612, 512), cv::Size(1224, 1024), cv::Size(685, 577)}) {
        cv::Mat low(sz, CV_8U);
        rng.fill(low, cv::RNG::UNIFORM, 0, 256);
        if (sz.width == 612)
            pixel(
                "nearest", 1, [&] { cv::resize(low, a, y.size(), 0, 0, cv::INTER_NEAREST); },
                [&] { return hc::resize(view(low), view(b), hc::Interpolation::Nearest, f.ws); });
        pixel(
            sz.width == 612    ? "linear"
            : sz.width == 1224 ? "linear2"
                               : "linearOther",
            1, [&] { cv::resize(low, a, y.size(), 0, 0, cv::INTER_LINEAR); },
            [&] { return hc::resize(view(low), view(b), hc::Interpolation::Linear, f.ws); });
    }
    cv::Mat score(H, W, CV_32F), half, q(H, W, CV_8S), decoded;
    rng.fill(score, cv::RNG::UNIFORM, -1., 1.);
    cv::convertFp16(score, half);
    rng.fill(q, cv::RNG::UNIFORM, -128, 128);
    float scale = .03125f;
    int zero = -6;
    const float cutoff = .2f;
    using T = hc::ScalarType;
    const auto layout = hc::Layout::NCHW;
    pixel(
        "thresholdToMask", 1, [&] { cv::compare(score, cutoff, a, cv::CMP_GT); },
        [&] {
            return hc::thresholdToMask({score.data, W, H, 1, T::F32, layout}, view(b), cutoff, f.ws);
        });
    pixel(
        "thresholdF16", 1,
        [&] {
            cv::convertFp16(half, decoded);
            cv::compare(decoded, cutoff, a, cv::CMP_GT);
        },
        [&] {
            return hc::thresholdToMask({half.data, W, H, 1, T::F16, layout}, view(b), cutoff, f.ws);
        });
    // With these parameters (q+6)/32 > 0.2 is exactly q > 0.
    pixel(
        "thresholdS8", 1, [&] { cv::compare(q, 0, a, cv::CMP_GT); },
        [&] {
            return hc::thresholdToMask({q.data, W, H, 1, T::S8, layout, 0, 0, &scale, &zero}, view(b),
                                       cutoff, f.ws);
        });
}
// Independent of the HSV image. Intersecting ellipses and background
// cut-outs produce occlusions, holes, contacts and multiple classes.
static cv::Mat scene() {
    cv::Mat label = cv::Mat::zeros(H, W, CV_8U);
    cv::RNG rng(846);
    for (int i = 0; i < 650; i++) {
        int x = rng.uniform(0, W), y = rng.uniform(0, H), cls = 1 + i % 7;
        int rx = rng.uniform(8, 67), ry = rng.uniform(8, 63);
        cv::ellipse(label, {x, y}, {rx, ry}, i * 23 % 180, 0, 360, cv::Scalar(cls), -1);
        if (i % 4 == 0)
            cv::circle(label, {x, y}, min(rx, ry) / 3, cv::Scalar(0), -1);
    }
    return label;
}
static void maxId(cv::Mat& scores, cv::Mat& dst, cv::Mat& best, cv::Mat& gt) {
    int h = dst.rows;
    scores.rowRange(0, h).copyTo(best);
    dst.setTo(0);
    for (int k = 1; k < 8; ++k) {
        auto plane = scores.rowRange(k * h, (k + 1) * h);
        cv::compare(plane, best, gt, cv::CMP_GT);
        dst.setTo(k, gt);
        cv::max(plane, best, best);
    }
}
static void segmentation(Input& f, Runner run, bool withScores) {
    auto label = scene();
    auto& ws = f.ws;
    auto& mask = f.mask;
    {
        cv::Mat scores(8 * H, W, CV_8S), a(H, W, CV_8U), b = a.clone(), best, gt, ids = a.clone();
        cv::RNG rng(11);
        rng.fill(scores, cv::RNG::UNIFORM, -128, 128);
        hc::TensorView tensor{scores.data, W, H, 8, hc::ScalarType::S8, hc::Layout::NCHW};
        run(
            "argmax", [&] { maxId(scores, a, best, gt); },
            [&] { check(hc::argmax(tensor, view(b), ws)); });
        same(a, b, "argmax");
        run(
            "argmaxToMask",
            [&] {
                maxId(scores, ids, best, gt);
                cv::compare(ids, 3, a, cv::CMP_EQ);
            },
            [&] { check(hc::argmaxToMask(tensor, view(b), 3, ws)); });
        same(a, b, "argmaxToMask");
        run(
            "classToMask", [&] { cv::compare(label, 3, a, cv::CMP_EQ); },
            [&] { check(hc::classToMask(view(label), view(b), 3, ws)); });
        same(a, b, "classToMask");
    }
    size_t count = 0;
    {
        cv::Mat a, b(H, W, CV_32S), stats, centers;
        vector<hc::Component> c(50000);
        hc::LabelView v{b.ptr<int>(), W, H, b.step[0]};
        int n;
        run(
            "components", [&] { n = cv::connectedComponents(mask, a, 8, CV_32S, cv::CCL_WU); },
            [&] { check(hc::connectedComponents(view(mask), v, count, ws)); });
        CHECK(size_t(n) == count && cv::norm(a, b, cv::NORM_INF) == 0);
        run(
            "componentsStats",
            [&] {
                n = cv::connectedComponentsWithStats(mask, a, stats, centers, 8, CV_32S, cv::CCL_WU);
            },
            [&] {
                check(hc::connectedComponentsWithStats(view(mask), v, c.data(), c.size(), count, ws));
            });
        CHECK(size_t(n) == count && cv::norm(a, b, cv::NORM_INF) == 0);
        for (int k = 0; k < n; k++) {
            auto s = stats.ptr<int>(k);
            auto r = c[k].box;
            CHECK(s[0] == r.x && s[1] == r.y && s[2] == r.width && s[3] == r.height &&
                  s[4] == int(c[k].pixels));
            CHECK(abs(c[k].centroid.x - centers.at<double>(k, 0)) < 1e-7 &&
                  abs(c[k].centroid.y - centers.at<double>(k, 1)) < 1e-7);
        }
    }
    Paths raw;
    vector<hc::Point> points(500000);
    vector<hc::Polygon> polys(50000);
    vector<hc::Contour> contours(50000);
    hc::ContourBuffer buf{contours.data(), contours.size(), points.data(), points.size()};
    hc::PolygonBuffer out{polys.data(), polys.size(), points.data(), points.size()};
    auto external = [&] { cv::findContours(mask, raw, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE); };
    vector<cv::Rect> boxes(50000);
    vector<double> areas(50000);
    run(
        "externalStats",
        [&] {
            external();
            for (size_t i = 0; i < raw.size(); i++) {
                boxes[i] = cv::boundingRect(raw[i]);
                areas[i] = cv::contourArea(raw[i]);
            }
        },
        [&] {
            check(hc::externalContourStats(view(mask), contours.data(), contours.size(), count, ws));
        });
    CHECK(count == raw.size());
    run("findContours", external, [&] { check(hc::findContours(view(mask), buf, ws)); });
    CHECK(buf.size == raw.size());
    run("findContoursPoly", external,
        [&] { check(hc::findContours(view(mask), out, ws, hc::Retrieval::External)); });
    CHECK(out.size == raw.size());
    vector<cv::Vec4i> tree;
    run(
        "findContoursTree",
        [&] { cv::findContours(mask, raw, tree, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE); },
        [&] { check(hc::findContours(view(mask), out, ws, hc::Retrieval::Tree)); });
    CHECK(out.size == raw.size());
    cv::Mat selected, large;
    Paths simplified(50000);
    vector<int> expectedClass(50000);
    size_t retained = 0;
    auto polygons = [&](cv::Mat& src, bool binary, bool simplify) {
        retained = 0;
        for (int id = 1; id <= (binary ? 1 : 7); id++) {
            if (!binary)
                cv::compare(src, id, selected, cv::CMP_EQ);
            cv::findContours(binary ? src : selected, raw, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            if (!simplify) {
                retained += raw.size();
                continue;
            }
            for (auto it = raw.rbegin(); it != raw.rend(); ++it) {
                if (cv::contourArea(*it) < areaLimit)
                    continue;
                auto& p = simplified.at(retained);
                cv::approxPolyDP(*it, p, eps, true);
                if (p.size() >= 3 && cv::contourArea(p) > 0)
                    expectedClass[retained++] = id;
            }
        }
    };
    auto verify = [&] {
        CHECK(out.size == retained);
        for (size_t i = 0; i < retained; i++) {
            const auto& p = simplified[i];
            auto r = polys[i];
            CHECK(r.class_id == expectedClass[i] && r.count == p.size());
            for (size_t j = 0; j < p.size(); j++) {
                auto pt = points[r.offset + j];
                CHECK(p[j] == cv::Point(pt.x, pt.y));
            }
        }
    };
    run(
        "findClassContours", [&] { polygons(label, false, false); },
        [&] { check(hc::findClassContours(view(label), out, ws)); });
    CHECK(out.size == retained);
    hc::PolygonOptions opt{eps, areaLimit};
    run(
        "maskToPolygons", [&] { polygons(mask, true, true); },
        [&] { check(hc::maskToPolygons(view(mask), out, ws, opt)); });
    verify();
    run(
        "labelMapToPolygons", [&] { polygons(label, false, true); },
        [&] { check(hc::labelMapToPolygons(view(label), out, ws, opt)); });
    verify();
    for (bool binary : {true, false}) {
        cv::Mat low;
        cv::resize(binary ? mask : label, low, {W / 4, H / 4}, 0, 0, cv::INTER_NEAREST);
        auto fn = binary ? hc::resizeMaskToPolygons : hc::resizeLabelMapToPolygons;
        run(
            binary ? "resizeMask" : "resizeLabel",
            [&] {
                cv::resize(low, large, mask.size(), 0, 0, cv::INTER_NEAREST);
                polygons(large, binary, true);
            },
            [&] { check(fn(view(low), W, H, out, ws, opt)); });
        verify();
    }
    if (!withScores)
        return;
    for (int ratio : {1, 4}) {
        cv::Mat low, src8, srcF, ref;
        cv::resize(mask, low, {W / ratio, H / ratio}, 0, 0, cv::INTER_NEAREST);
        low.convertTo(src8, CV_8S, 2. / 255, -1);
        low.convertTo(srcF, CV_32F, 2. / 255, -1);
        for (bool floating : {false, true}) {
            auto& src = floating ? srcF : src8;
            hc::TensorView t{src.data,
                             src.cols,
                             src.rows,
                             1,
                             floating ? hc::ScalarType::F32 : hc::ScalarType::S8,
                             hc::Layout::NCHW};
            cv::Mat small(src.size(), CV_8U);
            auto refFn = [&] {
                cv::compare(src, 0, ref, cv::CMP_GT);
                if (ratio > 1)
                    cv::resize(ref, large, mask.size(), 0, 0, cv::INTER_NEAREST);
                polygons(ratio == 1 ? ref : large, true, true);
            };
            string name = string("cut") + (floating ? "F32" : "S8") + (ratio == 1 ? "1x" : "4x");
            run(name + "Split", refFn, [&] {
                check(hc::thresholdToMask(t, view(small), 0, ws));
                check(ratio == 1 ? hc::maskToPolygons(view(small), out, ws, opt)
                                 : hc::resizeMaskToPolygons(view(small), W, H, out, ws, opt));
            });
            verify();
            run(name + "Fused", refFn,
                [&] { check(hc::thresholdToPolygons(t, 0, W, H, out, ws, opt)); });
            verify();
        }
    }
    // Use locally coherent scores with the same seven foreground classes.
    // The independent OpenCV pipeline actually decodes all eight planes.
    for (int ratio : {1, 4}) {
        int w = W / ratio, h = H / ratio;
        cv::Mat truth, scores(8 * h, w, CV_8S), best, gt, ref(h, w, CV_8U), ids(h, w, CV_8U);
        cv::resize(label, truth, {w, h}, 0, 0, cv::INTER_NEAREST);
        cv::RNG rng(1923);
        rng.fill(scores, cv::RNG::UNIFORM, -128, 32);
        for (int k = 0; k < 8; ++k)
            scores.rowRange(k * h, (k + 1) * h).setTo(73, truth == k);
        hc::TensorView tensor{scores.data, w, h, 8, hc::ScalarType::S8, hc::Layout::NCHW};
        auto cvPath = [&] {
            maxId(scores, ref, best, gt);
            if (ratio > 1)
                cv::resize(ref, large, mask.size(), 0, 0, cv::INTER_NEAREST);
            polygons(ratio > 1 ? large : ref, false, true);
        };
        auto split = [&] {
            check(hc::argmax(tensor, view(ids), ws));
            check(ratio == 1 ? hc::labelMapToPolygons(view(ids), out, ws, opt)
                             : hc::resizeLabelMapToPolygons(view(ids), W, H, out, ws, opt));
        };
        auto fused = [&] { check(hc::argmaxToPolygons(tensor, W, H, out, ws, opt)); };
        string prefix = ratio == 1 ? "scores1x" : "scores4x";
        run(prefix + "Split", cvPath, split);
        same(ref, truth, "generated scores");
        same(ref, ids, "split label map");
        verify();
        auto before = ws.scratchBytes();
        run(prefix + "Fused", cvPath, fused);
        verify();
        cerr << prefix << " rings=" << out.size << " vertices=" << out.point_size
             << " label_bytes=" << ids.total() << " scratch_before=" << before
             << " scratch_after=" << ws.scratchBytes() << endl;
    }
}
static void geometry(Input& f, Runner run) {
    Paths original, paths;
    cv::findContours(f.mask, original, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    vector<hc::Point> flat;
    vector<cv::Point2d> all;
    for (auto& p : original)
        if (cv::contourArea(p) >= areaLimit) {
            paths.push_back(p);
            for (auto q : p) {
                flat.push_back({q.x, q.y});
                all.emplace_back(q.x, q.y);
            }
        }
    size_t n = paths.size();
    CHECK(n > 0);
    cerr << "retained=" << n << " points=" << flat.size() << endl;
    vector<hc::Ring> rings;
    vector<hc::PointBuffer> out;
    vector<hc::Point> buffer(flat.size());
    size_t base = 0;
    for (auto& p : paths) {
        rings.push_back({flat.data() + base, p.size()});
        out.push_back({buffer.data() + base, p.size()});
        base += p.size();
    }
    vector<double> a(n), b(n);
    vector<cv::Rect> cvBox(n);
    vector<hc::Rect> hcBox(n);
    auto per = [&](const char* name, auto ref, auto impl) {
        run(
            name,
            [&] {
                for (size_t i = 0; i < n; i++)
                    ref(i);
            },
            [&] {
                for (size_t i = 0; i < n; i++)
                    check(impl(i));
            });
    };
    per(
        "boxPts", [&](size_t i) { cvBox[i] = cv::boundingRect(paths[i]); },
        [&](size_t i) { return hc::boundingRect(rings[i].points, rings[i].count, hcBox[i]); });
    for (size_t i = 0; i < n; i++) {
        auto r = hcBox[i];
        CHECK(cvBox[i] == cv::Rect(r.x, r.y, r.width, r.height));
    }
    per(
        "arcLength", [&](size_t i) { a[i] = cv::arcLength(paths[i], true); },
        [&](size_t i) { return hc::arcLength(rings[i], b[i]); });
    for (size_t i = 0; i < n; i++)
        CHECK(abs(a[i] - b[i]) < 1e-4);
    per(
        "contourArea", [&](size_t i) { a[i] = cv::contourArea(paths[i]); },
        [&](size_t i) { return hc::contourArea(rings[i], b[i]); });
    CHECK(a == b);
    vector<cv::Moments> ma(n);
    vector<hc::Moments> mb(n);
    per(
        "moments", [&](size_t i) { ma[i] = cv::moments(paths[i]); },
        [&](size_t i) { return hc::moments(rings[i], mb[i]); });
    for (size_t i = 0; i < n; i++)
        CHECK(ma[i].m00 == mb[i].m00);
    per(
        "pointPolygonTest",
        [&](size_t i) { a[i] = cv::pointPolygonTest(paths[i], {1224, 1024}, true); },
        [&](size_t i) { return hc::pointPolygonTest(rings[i], {1224, 1024}, b[i], true); });
    for (size_t i = 0; i < n; i++)
        CHECK(abs(a[i] - b[i]) < 1e-4);
    Paths p(n);
    per(
        "convexHull", [&](size_t i) { cv::convexHull(paths[i], p[i]); },
        [&](size_t i) { return hc::convexHull(rings[i], out[i], f.ws); });
    for (size_t i = 0; i < n; i++) {
        double area;
        check(hc::contourArea({out[i].points, out[i].size}, area));
        CHECK(area == cv::contourArea(p[i]));
    }
    vector<cv::RotatedRect> ra(n);
    vector<hc::RotatedRect> rb(n);
    per(
        "minAreaRect", [&](size_t i) { ra[i] = cv::minAreaRect(paths[i]); },
        [&](size_t i) { return hc::minAreaRect(rings[i], rb[i], f.ws); });
    for (size_t i = 0; i < n; i++)
        CHECK(abs(ra[i].size.area() - rb[i].width * rb[i].height) < .1);
    auto verify = [&] {
        for (size_t i = 0; i < n; i++) {
            CHECK(p[i].size() == out[i].size);
            for (size_t k = 0; k < p[i].size(); k++) {
                auto q = out[i].points[k];
                CHECK(p[i][k] == cv::Point(q.x, q.y));
            }
        }
    };
    per(
        "approxPolyDP", [&](size_t i) { cv::approxPolyDP(paths[i], p[i], eps, true); },
        [&](size_t i) { return hc::approxPolyDP(rings[i], out[i], eps, f.ws); });
    verify();
    run(
        "approxPolyDPBatch",
        [&] {
            for (size_t i = 0; i < n; i++)
                cv::approxPolyDP(paths[i], p[i], eps, true);
        },
        [&] { check(hc::approxPolyDPBatch(rings.data(), n, out.data(), eps, f.ws)); });
    verify();
    const cv::Matx33d transform(1.1, .2, 5., .05, .9, 3., .0001, .0003, 1.);
    vector<cv::Point2d> ca(all.size());
    vector<hc::PointF> cb(all.size());
    run(
        "perspectiveTransform", [&] { cv::perspectiveTransform(all, ca, transform); },
        [&] { check(hc::perspectiveTransform({flat.data(), flat.size()}, cb.data(), transform.val)); });
    for (size_t i = 0; i < ca.size(); i++)
        CHECK(abs(ca[i].x - cb[i].x) < 1e-8 && abs(ca[i].y - cb[i].y) < 1e-8);
    cv::Mat u = cv::Mat::zeros(H, W, CV_8U), v = u.clone();
    run(
        "fillPoly", [&] { cv::fillPoly(u, paths, 255, cv::LINE_8); },
        [&] { check(hc::fillPoly(view(v), rings.data(), n, 255, f.ws)); });
    same(u, v, "fillPoly");
}
// cvtColor needs the two NV12 planes in a single allocation. Present the
// same tightly packed frame to both libraries and exclude packing from time.
static void grayPacked(Input& f, Runner run) {
    cv::Mat src(H + H / 2, W, CV_8U), a(H, W, CV_8U), b(H, W, CV_8U);
    f.y.copyTo(src.rowRange(0, H));
    f.uv.reshape(1).copyTo(src.rowRange(H, src.rows));
    hc::NV12View packed{src.ptr(0), src.ptr(H), W, H, W, W};
    run(
        "nvGrayPacked", [&] { cv::cvtColor(src, a, cv::COLOR_YUV2GRAY_NV12); },
        [&] { check(hc::cvtColor(packed, view(b), hc::ColorCode::NV122GRAY)); });
    same(a, b, "nvGrayPacked");
}
int main(int argc, char** argv) try {
    const bool withScores = argc == 4 && string(argv[3]) == "--with-scores";
    CHECK(argc == 3 || withScores || (argc == 4 && string(argv[3]) == "--gray-only"));
    Runner run{stoi(argv[2])};
    CHECK(run.n > 0 && run.n % 2 == 1);
    cv::setNumThreads(1);
    cerr << "OpenCV " << CV_VERSION << " threads=1 frame=" << W << "x" << H
         << " warmups=2 paired alternating" << endl;
    Input f(argv[1]);
    cout << fixed << setprecision(6) << "id,n,opencv_ms,hc_cv_ms,speedup" << endl;
    if (argc == 3 || withScores) {
        images(f, run);
        segmentation(f, run, withScores);
        geometry(f, run);
    }
    grayPacked(f, run);
    cerr << "PASS" << endl;
    return 0;
} catch (const exception& e) {
    cerr << e.what() << endl;
    return 1;
}
