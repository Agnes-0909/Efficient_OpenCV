#pragma once
#include "rules.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstring>
#include <cmath>

namespace hc = hc_cv;
#define CHECK(expr)                                                                                    \
    do {                                                                                               \
        if (!(expr))                                                                                   \
            throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) +          \
                                     " " #expr);                                                       \
    } while (0)
inline void check(hc::Status s) {
    if (s != hc::Status::Ok)
        throw std::runtime_error(hc::statusString(s));
}
inline hc::ImageView view(cv::Mat& m) {
    return {m.data, m.cols, m.rows, m.step[0], m.channels()};
}
inline hc::NV12View nv(cv::Mat& y, cv::Mat& uv) {
    return {y.data, uv.data, y.cols, y.rows, y.step[0], uv.step[0]};
}
inline const cv::Mat crossKernel = cv::getStructuringElement(cv::MORPH_CROSS, {3, 3});
inline cv::Scalar scalar(const hc::u8* a) {
    return {double(a[0]), double(a[1]), double(a[2])};
}
inline void referenceRange(const cv::Mat& src, cv::Mat& dst, cv::Mat& tmp, hc::Rules r = rules) {
    for (std::size_t i = 0; i < r.include_count; i++) {
        auto t = r.include[i];
        cv::inRange(src, scalar(t.low), scalar(t.high), i ? tmp : dst);
        if (i)
            cv::bitwise_or(dst, tmp, dst);
    }
    for (std::size_t i = 0; i < r.exclude_count; i++) {
        auto t = r.exclude[i];
        cv::inRange(src, scalar(t.low), scalar(t.high), tmp);
        cv::bitwise_not(tmp, tmp);
        cv::bitwise_and(dst, tmp, dst);
    }
}
inline void toNV12(cv::Mat bgr, cv::Mat& y, cv::Mat& uv) {
    cv::Mat planar;
    cv::cvtColor(bgr, planar, cv::COLOR_BGR2YUV_I420);
    y = planar.rowRange(0, bgr.rows).clone();
    uv.create(bgr.rows / 2, bgr.cols / 2, CV_8UC2);
    const auto u = planar.data + y.total(), v = u + y.total() / 4;
    for (std::size_t i = 0; i < uv.total(); i++) {
        uv.data[2 * i] = u[i];
        uv.data[2 * i + 1] = v[i];
    }
}
inline void same(cv::Mat a, cv::Mat b, const char* name) {
    CHECK(a.size() == b.size() && a.type() == b.type());
    if (!cv::norm(a, b, cv::NORM_INF))
        return;
    for (int y = 0; y < a.rows; y++)
        for (int i = 0; i < a.cols * a.channels(); i++) {
            if (a.ptr(y)[i] != b.ptr(y)[i]) {
                std::cerr << name << " row=" << y << " byte=" << i << " expected=" << int(a.ptr(y)[i])
                          << " actual=" << int(b.ptr(y)[i]) << " size=" << a.size() << "\n";
                throw std::runtime_error(name);
            }
        }
}

#include <fstream>
inline void input(std::string name, int w, int h, cv::Mat& y, cv::Mat& uv) {
    if (name.size() > 4 &&
        (name.substr(name.size() - 4) == ".png" || name.substr(name.size() - 4) == ".jpg")) {
        auto bgr = cv::imread(name);
        CHECK(!bgr.empty() && bgr.cols == w && bgr.rows == h);
        toNV12(bgr, y, uv);
        return;
    }
    CHECK(w > 0 && h > 0 && !(w % 2) && !(h % 2));
    y.create(h, w, CV_8U);
    uv.create(h / 2, w / 2, CV_8UC2);
    if (name == "noise") {
        cv::RNG rng(846);
        rng.fill(y, cv::RNG::UNIFORM, 0, 256);
        rng.fill(uv, cv::RNG::UNIFORM, 0, 256);
    } else if (name == "black" || name == "white") {
        y.setTo(name == "black" ? 16 : 235);
        uv.setTo(cv::Scalar(128, 128));
    } else if (name == "dense") {
        cv::Mat image(h, w, CV_8UC3, cv::Scalar(12, 110, 24));
        for (int j = 0; j < h; j += 32)
            for (int i = 0; i < w; i += 32)
                cv::rectangle(image, cv::Rect(i, j, 10, 32), cv::Scalar(110, 87, 92), -1);
        for (int j = 0; j < h; j += 32)
            cv::line(image, {0, j}, {w - 1, j}, cv::Scalar(110, 87, 92), 7);
        toNV12(image, y, uv);
    } else {
        std::ifstream f(name, std::ios::binary);
        CHECK(f.read(reinterpret_cast<char*>(y.data), y.total()));
        CHECK(f.read(reinterpret_cast<char*>(uv.data), y.total() / 2));
    }
}
