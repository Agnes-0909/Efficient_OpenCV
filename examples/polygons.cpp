// An application supplies CPU-readable tensor memory and handles BPU cache synchronization.
#include "hc_cv.h"
#include <algorithm>
#include <iostream>
#include <vector>

struct Segmenter {
    hc_cv::Workspace workspace;
    std::vector<hc_cv::u8> labels;
    std::vector<hc_cv::Polygon> polygons;
    std::vector<hc_cv::Point> points;
    hc_cv::PolygonBuffer output{};
    hc_cv::PolygonOptions options{1.0, 10.0, hc_cv::Retrieval::Tree};
    hc_cv::Status prepare(int width, int height) {
        auto status = workspace.prepare(width, height, 4);
        if (status != hc_cv::Status::Ok)
            return status;
        labels.resize(std::size_t(width) * height);
        polygons.resize(1024);
        points.resize(65536);
        return status;
    }
    hc_cv::Status extract(hc_cv::ConstImageView labelMap) {
        auto run = [&] {
            output = {polygons.data(), polygons.size(), points.data(), points.size()};
            return hc_cv::labelMapToPolygons(labelMap, output, workspace, options);
        };
        auto s = run();
        if (s != hc_cv::Status::InsufficientCapacity)
            return s;
        if (output.size <= polygons.size() && output.point_size <= points.size())
            return s;
        polygons.resize(std::max(polygons.size(), output.size));
        points.resize(std::max(points.size(), output.point_size));
        return run();
    }
    hc_cv::Status process(hc_cv::TensorView scores) {
        if (scores.width < 1 || scores.height < 1 ||
            std::size_t(scores.width) * scores.height > labels.size())
            return hc_cv::Status::InvalidArgument;
        hc_cv::ImageView map{labels.data(), scores.width, scores.height, std::size_t(scores.width)};
        auto s = hc_cv::argmax(scores, map, workspace);
        if (s != hc_cv::Status::Ok)
            return s;
        return extract(map);
    }
};

int main() {
    // Three NCHW planes. Class 2 inside class 1 produces a hole for class 1.
    constexpr int w = 612, h = 512;
    std::vector<hc_cv::u8> scores(3 * w * h, 0);
    for (int y = 40; y < 160; y++)
        for (int x = 80; x < 240; x++) {
            int cls = (x >= 110 && x < 160 && y >= 70 && y < 100) ? 2 : 1;
            scores[(cls * h + y) * w + x] = 1;
        }
    Segmenter model;
    if (model.prepare(w, h) != hc_cv::Status::Ok)
        return 1;
    hc_cv::TensorView tensor{scores.data(), w, h, 3, hc_cv::ScalarType::U8, hc_cv::Layout::NCHW};
    if (model.process(tensor) != hc_cv::Status::Ok)
        return 2;
    // Example only. Pixel-center mapping from 612x512 to 2448x2048 without padding.
    const double transform[9] = {4, 0, 1.5, 0, 4, 1.5, 0, 0, 1};
    std::vector<hc_cv::PointF> mapped;
    for (std::size_t i = 0; i < model.output.size; i++) {
        auto polygon = model.output.polygons[i];
        hc_cv::Ring ring{model.output.points + polygon.offset, polygon.count};
        mapped.resize(polygon.count);
        if (hc_cv::perspectiveTransform(ring, mapped.data(), transform) != hc_cv::Status::Ok)
            return 3;
        std::cout << "class=" << int(polygon.class_id) << " parent=" << polygon.parent
                  << " hole=" << polygon.hole;
        for (auto p : mapped)
            std::cout << " (" << p.x << "," << p.y << ")";
        std::cout << "\n";
    }
    return model.output.size == 3 && model.output.polygons[1].parent == 0 ? 0 : 4;
}
