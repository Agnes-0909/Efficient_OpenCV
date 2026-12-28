#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__GNUC__)
#define HC_CV_API __attribute__((visibility("default")))
#else
#define HC_CV_API
#endif

namespace hc_cv {
using u8 = std::uint8_t;
enum class Status : int {
    Ok,
    InvalidArgument,
    NotReady,
    InsufficientCapacity,
    AllocationFailed,
    ThreadError
};
HC_CV_API const char* statusString(Status) noexcept;

// Positive byte strides. Views never own memory. Input/output spans must not overlap.
// Each view is isolated: pixels outside its rectangle are never read.
struct ConstImageView {
    const u8* data;
    int width, height;
    std::size_t stride;
    int channels = 1; // interleaved 1 or 3
};
struct ImageView {
    u8* data;
    int width, height;
    std::size_t stride;
    int channels = 1;
    operator ConstImageView() const noexcept { return {data, width, height, stride, channels}; }
};
struct NV12View {
    const u8 *y, *uv;
    int width, height; // even dimensions and chroma-aligned origin
    std::size_t y_stride, uv_stride;
};
struct Range {
    u8 low[3], high[3];
}; // inclusive, only index 0 for gray
struct Rules {
    const Range* include;
    std::size_t include_count;
    const Range* exclude = nullptr;
    std::size_t exclude_count = 0;
};
struct Point {
    int x, y;
};
struct Rect {
    int x, y, width, height;
};
struct Contour {
    Rect box;
    double area;               // unsigned geometric area
    std::size_t offset, count; // index into optional points array and number of vertices
};
struct ContourBuffer {
    Contour* contours;
    std::size_t capacity;
    Point* points = nullptr; // nullptr disables vertex output
    std::size_t point_capacity = 0;
    std::size_t size = 0, point_size = 0; // required counts even on InsufficientCapacity
};

namespace detail {
struct Access;
}
// One workspace per concurrent caller. prepare() replaces previous storage on success.
// threads includes the calling thread. Contour runs and the padded fallback share storage.
class HC_CV_API Workspace {
  public:
    Workspace() noexcept = default;
    ~Workspace();
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    Status prepare(int max_width, int max_height, unsigned threads = 1, bool contours = false) noexcept;
    std::size_t scratchBytes() const noexcept;

  private:
    friend struct detail::Access;
    void* impl_ = nullptr;
};

enum class TableMode { Compact, Direct };
// Build outside the frame loop. Concurrent readers may share a finished table.
class HC_CV_API ColorLUT {
  public:
    ColorLUT() noexcept = default;
    ~ColorLUT();
    ColorLUT(const ColorLUT&) = delete;
    ColorLUT& operator=(const ColorLUT&) = delete;
    Status build(Rules hsv, TableMode mode = TableMode::Compact, bool prefilter = true) noexcept;
    std::size_t bytes() const noexcept;

  private:
    friend struct detail::Access;
    void* impl_ = nullptr;
};

// Binary threshold: (src > cutoff) XOR inverse. Range output is always 0/255.
HC_CV_API Status threshold(ConstImageView, ImageView, u8 cutoff, u8 maximum = 255,
                           bool inverse = false) noexcept;
HC_CV_API Status inRange(ConstImageView, ImageView, Range) noexcept;
HC_CV_API Status inRangeMulti(ConstImageView, ImageView, Rules) noexcept;
HC_CV_API Status bitwise_and(ConstImageView, ConstImageView, ImageView) noexcept;
HC_CV_API Status bitwise_or(ConstImageView, ConstImageView, ImageView) noexcept;
HC_CV_API Status bitwise_not(ConstImageView, ImageView) noexcept;
HC_CV_API Status countNonZero(ConstImageView, std::size_t& count) noexcept;
HC_CV_API Status boundingRect(ConstImageView mask, Rect&) noexcept;
HC_CV_API Status boundingRect(const Point*, std::size_t count, Rect&) noexcept;

// HSV H=0..179, S/V=0..255. NV12 to BGR uses limited-range BT.601, gray copies Y.
enum class ColorCode { BGR2GRAY, BGR2HSV, GRAY2BGR, NV122BGR, NV122GRAY, NV122HSV };
HC_CV_API Status cvtColor(ConstImageView, ImageView, ColorCode) noexcept;
HC_CV_API Status cvtColor(NV12View, ImageView, ColorCode) noexcept;
// Fused BGR2GRAY + threshold, or BGR2HSV + inRangeMulti. Output is U8 C1.
HC_CV_API Status bgrGrayThreshold(ConstImageView bgr, ImageView mask, u8 cutoff, u8 maximum = 255,
                                  bool inverse = false) noexcept;
HC_CV_API Status bgrToMask(ConstImageView bgr, ImageView mask, Rules hsv) noexcept;
HC_CV_API Status nv12ToMask(NV12View, ImageView, const ColorLUT&,
                            Workspace* workers = nullptr) noexcept;

// U8 one-channel, centered 3x3 cross, one iteration, neutral border at each stage.
enum class Morph { Erode, Dilate, Open, Close, CloseOpen };
HC_CV_API Status erode3x3(ConstImageView, ImageView) noexcept;
HC_CV_API Status dilate3x3(ConstImageView, ImageView) noexcept;
HC_CV_API Status morphologyEx(ConstImageView, ImageView, Morph, Workspace&) noexcept;
HC_CV_API Status closeOpen3x3(ConstImageView, ImageView, Workspace&) noexcept;
// Binary-only fast path. Input must consist entirely of 0 and 255.
HC_CV_API Status binaryCloseOpen3x3(ConstImageView, ImageView, Workspace&) noexcept;
HC_CV_API Status nv12ToMaskCloseOpen3x3(NV12View, ImageView, const ColorLUT&, Workspace&) noexcept;

// External contours only, 8-connectivity, simplified straight runs (CHAIN_APPROX_SIMPLE).
// Contour order follows reverse raster discovery. Access vertices by offset, not storage order.
// On insufficient capacity ignore partial output and retry with size/point_size slots.
HC_CV_API Status findContours(ConstImageView, ContourBuffer&, Workspace&) noexcept;
HC_CV_API Status externalContourStats(ConstImageView, Contour*, std::size_t capacity,
                                      std::size_t& required, Workspace&) noexcept;

// Single-frame tensor, byte strides. Zero strides select a tightly packed layout.
// Optional scale and zero_point are per-channel arrays. Floating inputs must be finite.
enum class ScalarType { U8, S8, F16, F32 };
enum class Layout { NCHW, NHWC };
struct TensorView {
    const void* data;
    int width, height, channels; // 1..256 classes, first maximum wins
    ScalarType type;
    Layout layout;
    std::size_t row_stride = 0, plane_stride = 0; // plane_stride is zero for NHWC
    const float* scale = nullptr;
    const int* zero_point = nullptr;
};
HC_CV_API Status argmax(TensorView, ImageView labels, Workspace&) noexcept;
HC_CV_API Status argmaxToMask(TensorView, ImageView mask, u8 class_id, Workspace&) noexcept;
HC_CV_API Status thresholdToMask(TensorView single_channel, ImageView mask, float cutoff,
                                 Workspace&) noexcept;
HC_CV_API Status classToMask(ConstImageView labels, ImageView mask, u8 class_id, Workspace&) noexcept;
enum class Interpolation { Nearest, Linear };
HC_CV_API Status resize(ConstImageView, ImageView, Interpolation, Workspace&) noexcept;

struct PointF {
    double x, y;
};
struct PointBuffer {
    Point* points;
    std::size_t capacity;
    std::size_t size = 0;
};
struct Ring {
    const Point* points;
    std::size_t count;
};
struct Moments {
    double m00, m10, m01, m20, m11, m02;
};
struct RotatedRect {
    PointF center;
    double width, height, angle_degrees;
};
HC_CV_API Status arcLength(Ring, double& length, bool closed = true) noexcept;
HC_CV_API Status contourArea(Ring, double& area, bool oriented = false) noexcept;
HC_CV_API Status moments(Ring, Moments&) noexcept;
HC_CV_API Status approxPolyDP(Ring, PointBuffer&, double epsilon, Workspace&,
                              bool closed = true) noexcept;
HC_CV_API Status convexHull(Ring, PointBuffer&, Workspace&) noexcept;
HC_CV_API Status minAreaRect(Ring, RotatedRect&, Workspace&) noexcept;
HC_CV_API Status pointPolygonTest(Ring, PointF, double& result, bool measure_distance = false) noexcept;
// Row-major 3x3 homography, subpixel output. A zero denominator is invalid.
HC_CV_API Status perspectiveTransform(Ring, PointF* output, const double matrix[9]) noexcept;
// Even-odd interior plus integer line boundaries. Uncovered pixels are unchanged.
HC_CV_API Status fillPoly(ImageView, const Ring*, std::size_t count, u8 value, Workspace&) noexcept;

enum class Retrieval { External, Tree };
struct Polygon {
    u8 class_id; // binary mask foreground is class 1
    bool hole;
    int parent; // index within this output, -1 for roots
    Rect box;
    double area; // original contour geometry before simplification
    std::size_t offset, count;
};
struct PolygonBuffer {
    Polygon* polygons;
    std::size_t capacity;
    Point* points;
    std::size_t point_capacity;
    std::size_t size = 0, point_size = 0;
};
struct PolygonOptions {
    double epsilon = 1.0; // zero keeps CHAIN_APPROX_SIMPLE vertices
    double min_area = 0;
    Retrieval retrieval = Retrieval::External;
    int background = 0;    // label maps only, -1 includes every class
    bool relative = false; // epsilon as a fraction of the closed perimeter
};
// Ordered by class then discovery. Rings omit the duplicate closing vertex.
// Raw contour APIs retain points/lines. Polygon APIs discard degenerate rings.
// All sized outputs report required counts on InsufficientCapacity.
HC_CV_API Status findContours(ConstImageView, PolygonBuffer&, Workspace&, Retrieval) noexcept;
HC_CV_API Status findClassContours(ConstImageView, PolygonBuffer&, Workspace&,
                                   Retrieval = Retrieval::External, int background = 0) noexcept;
HC_CV_API Status maskToPolygons(ConstImageView, PolygonBuffer&, Workspace&,
                                PolygonOptions = {}) noexcept;
HC_CV_API Status labelMapToPolygons(ConstImageView, PolygonBuffer&, Workspace&,
                                    PolygonOptions = {}) noexcept;
// Equivalent to nearest resize followed by polygon extraction, without a
// destination image. Workspace dimensions, epsilon and area refer to the target.
HC_CV_API Status resizeMaskToPolygons(ConstImageView, int width, int height, PolygonBuffer&, Workspace&,
                                      PolygonOptions = {}) noexcept;
HC_CV_API Status resizeLabelMapToPolygons(ConstImageView, int width, int height, PolygonBuffer&,
                                          Workspace&, PolygonOptions = {}) noexcept;
// Argmax, nearest-neighbor resize to width x height, then label polygons.
// Use the tensor dimensions for no resize. No full label image is required.
HC_CV_API Status argmaxToPolygons(TensorView, int width, int height, PolygonBuffer&, Workspace&,
                                  PolygonOptions = {}) noexcept;
// Single-channel threshold (> cutoff), nearest resize and binary polygons.
// Coordinates and filtering use the target dimensions. Foreground class is 1.
HC_CV_API Status thresholdToPolygons(TensorView, float cutoff, int width, int height, PolygonBuffer&,
                                     Workspace&, PolygonOptions = {}) noexcept;
// Apply a 3x3 cross closing and then opening at source resolution.
// No full intermediate mask. Binary input must contain only 0 and 255.
// Tensor scores use strict > cutoff, followed by morphology, then nearest
// projection. Area and epsilon refer to the target grid.
HC_CV_API Status binaryCloseOpenToPolygons(ConstImageView binary, PolygonBuffer&, Workspace&,
                                           PolygonOptions = {}) noexcept;
HC_CV_API Status bgrCloseOpenToPolygons(ConstImageView bgr, Rules hsv, PolygonBuffer&, Workspace&,
                                        PolygonOptions = {}) noexcept;
HC_CV_API Status nv12CloseOpenToPolygons(NV12View, const ColorLUT&, PolygonBuffer&, Workspace&,
                                         PolygonOptions = {}) noexcept;
HC_CV_API Status thresholdCloseOpenToPolygons(TensorView, float cutoff, int width, int height,
                                              PolygonBuffer&, Workspace&, PolygonOptions = {}) noexcept;
HC_CV_API Status approxPolyDPBatch(const Ring*, std::size_t, PointBuffer*, double epsilon, Workspace&,
                                   bool closed = true) noexcept;

struct LabelView {
    std::int32_t* data;
    int width, height;
    std::size_t stride;
}; // byte stride
struct Component {
    Rect box;
    std::size_t pixels;
    PointF centroid;
};
// Includes background at index 0. Foreground labels follow first raster occurrence.
HC_CV_API Status connectedComponentsWithStats(ConstImageView, LabelView, Component*,
                                              std::size_t capacity, std::size_t& required, Workspace&,
                                              int connectivity = 8) noexcept;
HC_CV_API Status connectedComponents(ConstImageView, LabelView, std::size_t& required, Workspace&,
                                     int connectivity = 8) noexcept;
} // namespace hc_cv
#undef HC_CV_API
