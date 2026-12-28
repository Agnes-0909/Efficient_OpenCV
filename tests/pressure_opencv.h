// Optional comparison backend. The ordinary pressure build and SDK do not
// use OpenCV. Both engines check completed frames against the same Fixture.
#pragma once

static const bool useOpenCV = [] {
    const char* s = getenv("HC_PRESSURE_ENGINE");
    if (!s || string(s) == "v8")
        return false;
    if (string(s) == "opencv")
        return true;
    throw runtime_error("unknown HC_PRESSURE_ENGINE");
}();

struct TimedResult : Result {
    cv::Mat bgr, hsv, binary, scratch, work, filtered, projected;
    vector<vector<cv::Point>> contours;
    vector<cv::Point> polygon;

    bool process(const Frame& f, const hc::ColorLUT& lut, hc::Workspace& ws) {
        if (!useOpenCV)
            return Result::process(f, lut, ws);
        // Mat views wrap immutable per-stream inputs. No file I/O or repacking.
        auto* ptr = const_cast<hc::u8*>(f.data.data());
        cv::Mat raw;
        switch (f.path) {
        case Path::NV12:
        case Path::Bgr: {
            cv::Mat input;
            if (f.path == Path::NV12) {
                cv::cvtColorTwoPlane(cv::Mat(H, W, CV_8U, ptr),
                                     cv::Mat(H / 2, W / 2, CV_8UC2, ptr + N), bgr,
                                     cv::COLOR_YUV2BGR_NV12);
                input = bgr;
            } else {
                input = cv::Mat(H, W, CV_8UC3, ptr);
            }
            cv::cvtColor(input, hsv, cv::COLOR_BGR2HSV);
            referenceRange(hsv, binary, scratch);
            raw = binary;
            break;
        }
        case Path::Binary:
            raw = cv::Mat(H, W, CV_8U, ptr);
            break;
        case Path::S8:
        case Path::S8x4:
        case Path::F32: {
            int factor = f.path == Path::S8x4 ? 4 : 1;
            int type = f.path == Path::F32 ? CV_32F : CV_8S;
            cv::compare(cv::Mat(H / factor, W / factor, type, ptr), 0, binary, cv::CMP_GT);
            raw = binary;
            break;
        }
        default:
            throw runtime_error("unsupported OpenCV comparison path");
        }
        cv::morphologyEx(raw, work, cv::MORPH_CLOSE, crossKernel);
        cv::morphologyEx(work, filtered, cv::MORPH_OPEN, crossKernel);
        if (raw.cols != W)
            cv::resize(filtered, projected, {W, H}, 0, 0, cv::INTER_NEAREST);
        cv::findContours(raw.cols == W ? filtered : projected, contours, cv::RETR_EXTERNAL,
                         cv::CHAIN_APPROX_SIMPLE);
        count = vertices = 0;
        // The public hc_cv format is in discovery order and contains geometry
        // of the original ring plus vertices of its simplified polygon.
        for (auto it = contours.rbegin(); it != contours.rend(); ++it) {
            double area = cv::contourArea(*it);
            if (area < 20)
                continue;
            cv::approxPolyDP(*it, polygon, .5, true);
            if (polygon.size() < 3 || cv::contourArea(polygon) == 0)
                continue;
            if (count == shapes.size() || vertices + polygon.size() > points.size())
                return false;
            auto box = cv::boundingRect(*it);
            shapes[count++] = {1, false, -1, {box.x, box.y, box.width, box.height},
                               area, vertices, polygon.size()};
            for (auto p : polygon)
                points[vertices++] = {p.x, p.y};
        }
        return true;
    }
};
