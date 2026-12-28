// Run without arguments for two rectangles and one isolated pixel.
// Optionally pass a packed 2448x2048 NV12 frame from tests/stress_frames.py.
#include "hc_cv.h"
#include "../tests/rules.h" // The same HSV ranges as the OpenCV measurements.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace hc = hc_cv;
constexpr int W = 2448, H = 2048;
constexpr int SW = W / 4, SH = H / 4;

static void check(hc::Status s) {
    if (s != hc::Status::Ok)
        throw std::runtime_error(hc::statusString(s));
}

static void makeInput(hc::ImageView bgr, const char* path) {
    if (path) {
        std::ifstream file(path, std::ios::binary);
        std::vector<hc::u8> frame(W * H * 3 / 2);
        if (!file.read(reinterpret_cast<char*>(frame.data()), frame.size()) || file.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Expected one packed 2448x2048 NV12 frame");
        hc::NV12View nv{frame.data(), frame.data() + W * H, W, H, W, W};
        check(hc::cvtColor(nv, bgr, hc::ColorCode::NV122BGR));
        return;
    }
    auto green = [&](int x, int y, int width, int height) {
        for (int j = y; j < y + height; ++j)
            for (int i = x; i < x + width; ++i) {
                auto* pixel = bgr.data + j * bgr.stride + 3 * i;
                pixel[0] = 25;
                pixel[1] = 145;
                pixel[2] = 46;
            }
    };
    green(64, 64, 32, 24);
    green(256, 160, 64, 40);
    green(512, 312, 1, 1);
}

int main(int argc, char** argv) try {
    if (argc > 2)
        throw std::runtime_error("Usage: tasks [field.nv12]");
    hc::Workspace ws;
    check(ws.prepare(W, H, 1, true));
    std::vector<hc::u8> pixels(W * H * 3), raw(W * H), filtered(W * H);
    hc::ImageView bgr{pixels.data(), W, H, W * 3, 3};
    hc::ImageView mask{raw.data(), W, H, W};
    hc::ImageView clean{filtered.data(), W, H, W};
    makeInput(bgr, argc == 2 ? argv[1] : nullptr);

    // Select foreground from the BGR image using the HSV rules.
    check(hc::bgrToMask(bgr, mask, rules));
    std::size_t foreground = 0;
    check(hc::countNonZero(mask, foreground));
    std::cout << "foreground_pixels=" << foreground << '\n';

    // Prepare synthetic scores only for this demo. Use model memory directly in production.
    std::vector<std::int8_t> scores(SW * SH);
    for (int y = 0; y < SH; ++y)
        for (int x = 0; x < SW; ++x)
            scores[y * SW + x] = raw[(4 * y) * W + 4 * x] ? 1 : -1;

    hc::TensorView input{scores.data(), SW, SH, 1, hc::ScalarType::S8, hc::Layout::NCHW};
    std::vector<hc::Polygon> rings(1024);
    std::vector<hc::Point> points(16384);
    hc::PolygonBuffer out{};
    auto extract = [&] {
        out = {rings.data(), rings.size(), points.data(), points.size()};
        return hc::thresholdCloseOpenToPolygons(input, 0.f, W, H, out, ws, {0.5, 20.0});
    };
    auto status = extract();
    if (status == hc::Status::InsufficientCapacity) {
        rings.resize(out.size);
        points.resize(out.point_size);
        status = extract();
    }
    check(status);
    std::cout << "polygons=" << out.size << " vertices=" << out.point_size << '\n';

    // This branch uses the full-resolution mask. Label zero is the background.
    check(hc::binaryCloseOpen3x3(mask, clean, ws));
    std::vector<std::int32_t> ids(W * H);
    hc::LabelView labels{ids.data(), W, H, W * sizeof(std::int32_t)};
    std::vector<hc::Component> stats(2048);
    std::size_t count = 0;
    auto label = [&] {
        return hc::connectedComponentsWithStats(clean, labels, stats.data(), stats.size(),
                                                count, ws, 8);
    };
    status = label();
    if (status == hc::Status::InsufficientCapacity) {
        stats.resize(count);
        status = label();
    }
    check(status);
    std::cout << "components=" << count - 1 << '\n';
    if (count > 1) {
        const auto& c = stats[1];
        std::cout << "first_box=(" << c.box.x << "," << c.box.y << "," << c.box.width << ","
                  << c.box.height << ") pixels=" << c.pixels << " centroid=(" << c.centroid.x
                  << "," << c.centroid.y << ")\n";
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
