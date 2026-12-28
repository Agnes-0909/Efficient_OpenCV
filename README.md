# hc_cv

**hc_cv 是面向 ARM 端侧的 C++ 图像处理库。** 它能将分割模型的输出直接转成多边形，按 HSV 范围从相机图像中筛选目标，也能从二值掩膜中统计每个目标的位置、面积和质心。

针对地平线 RDK X5，hc_cv 使用 NEON 和可复用的工作区，把常用的连续操作合并到一次调用中，减少整幅中间图的读写。接入只需 [hc_cv.h](include/hc_cv.h) 和 [libhc_cv.so](lib/libhc_cv.so)，运行时无需 OpenCV。

## 三个任务能省多少时间

下表是 X5 上的**单线程、单帧耗时中位数**。每个单元格按 **OpenCV → hc_cv** 排列，括号内为加速比。

| 任务 | 无额外负载 | 同时运行四线程模拟业务 |
|---|---:|---:|
| 语义分割后处理 · 分数图 → 多边形 | 34.30 → **2.63 ms**（13.05×） | 36.06 → **2.69 ms**（13.39×） |
| HSV 颜色筛选 · BGR → 二值掩膜 | 350.46 → **14.25 ms**（24.59×） | 358.02 → **14.38 ms**（24.90×） |
| 连通域统计 · 掩膜 → 标签、框和质心 | 118.59 → **13.05 ms**（9.09×） | 118.75 → **13.82 ms**（8.60×） |

三项分别计时。分割输入为 612×512 的单通道分数图，输出坐标对应 2448×2048 原图。另两项均处理 2448×2048 全图。配图放大了合成测试帧的局部，右侧显示无额外负载时的整帧耗时。

只替换某个 OpenCV 函数时，查看[算子级性能对比](#算子级性能对比)。

## 在 X5 上快速运行

在工程根目录执行以下命令，直接链接随工程提供的 Linux AArch64 动态库。

```sh
mkdir -p build
g++ -std=c++17 -O3 -Iinclude examples/tasks.cpp -Llib -lhc_cv \
    -Wl,-rpath,'$ORIGIN/../lib' -o build/tasks
./build/tasks
```

[完整示例](examples/tasks.cpp)会生成两个绿色矩形和一个孤立噪点。HSV 筛选保留了噪点，闭开运算将它去除，最后得到两个目标。

```text
foreground_pixels=3329
polygons=2 vertices=32
components=2
first_box=(64,64,32,24) pixels=764 centroid=(79.5,75.5)
```

下方三个案例展示的是同一组基准帧上的独立调用，输出数量与上面的双矩形示例不同。可以用文末的命令复现。

<details>
<summary>三个案例共用的头文件、错误处理和工作区</summary>

在源文件开头引入头文件，并定义状态检查函数。

```cpp
#include "hc_cv.h"
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace hc = hc_cv;
void check(hc::Status s) {
    if (s != hc::Status::Ok)
        throw std::runtime_error(hc::statusString(s));
}
```

在帧循环外准备工作区和各案例的输出缓冲区，后续帧复用这些内存。

```cpp
constexpr int W = 2448, H = 2048;
hc::Workspace ws;
check(ws.prepare(W, H, 1, true));  // 1 个线程，预留轮廓提取空间
```

</details>

## 案例一 · 从语义分割分数图提取多边形

![分割分数图和简化后的多边形，OpenCV 34.30 ms，hc_cv 2.63 ms](examples/images/segmentation.png)

模型输出 612×512 的单通道分数，业务需要原图上的目标边界。用 `thresholdCloseOpenToPolygons` 可以直接得到多边形。黄点是简化后的顶点，零散小块在闭开和面积筛选后被去除。

```cpp
// scores 是已有的单通道 int8 分数数组，分数大于 0 的像素为前景。
hc::TensorView input{scores.data(), 612, 512, 1, hc::ScalarType::S8, hc::Layout::NCHW};
std::vector<hc::Polygon> rings(1024);
std::vector<hc::Point> points(16384);
hc::PolygonBuffer out{rings.data(), rings.size(), points.data(), points.size()};
hc::PolygonOptions opt{0.5, 20.0};  // 简化容差 0.5 px，最小几何面积 20 px²
check(hc::thresholdCloseOpenToPolygons(input, 0.f, W, H, out, ws, opt));
```

OpenCV 对照依次执行阈值判断、3×3 十字核闭运算和开运算、最近邻放大、提取外轮廓、面积筛选和 `approxPolyDP`。hc_cv 在分数图尺寸上完成闭开，直接输出原图坐标，省去整幅放大掩膜。

本帧得到 **539 个多边形、9,659 个顶点**，与 OpenCV 逐点一致。`out.size` 是多边形数量。第 `i` 个多边形的顶点从 `out.points + rings[i].offset` 开始，共 `rings[i].count` 个。多类别分数可用 `argmaxToPolygons`，也可参考[带孔洞的多类别示例](examples/polygons.cpp)。

## 案例二 · 按 HSV 范围筛选绿色目标

![输入绿色目标和筛选后的掩膜，OpenCV 350.46 ms，hc_cv 14.25 ms](examples/images/hsv.png)

已有 BGR 图像，只需要知道哪些像素符合颜色规则时，用 `bgrToMask`。白色表示选中，输出值为 255，其他像素为 0。

```cpp
// pixels 保存紧密排列的 BGR 数据，rules 使用示例中的 HSV 区间。
std::vector<hc::u8> raw(W * H);
hc::ConstImageView bgr{pixels.data(), W, H, W * 3, 3};
hc::ImageView mask{raw.data(), W, H, W};
check(hc::bgrToMask(bgr, mask, rules));
```

实测使用[四组正选和四组排除区间](tests/rules.h)。像素命中任一正选且未命中任何排除区间才会保留。OpenCV 对照包含 BGR 转 HSV、8 次 `inRange` 和掩膜逻辑运算。**24.59× 是整套多区间筛选流程的加速比**。同样在无额外负载下，单独做 BGR 转 HSV 为 **2.06×**，对已有的 HSV 图做单区间筛选为 **6.81×**。

本帧选出 **170,008 个前景像素**，两边的掩膜逐像素一致。若只筛一个绿色区间，把上述 `rules` 换成下面的规则即可。

```cpp
const hc::Range green{{35, 96, 40}, {85, 255, 255}};  // H、S、V 的上下界均包含
const hc::Rules rules{&green, 1};
```

## 案例三 · 统计目标数量、面积和质心

![二值掩膜和带目标框及质心的连通域，OpenCV 118.59 ms，hc_cv 13.05 ms](examples/images/components.png)

需要数目标、按像素面积过滤小块或获取目标中心时，用 `connectedComponentsWithStats`。图中黄框是外接矩形，白色十字是质心。

```cpp
// clean 是已完成闭开运算的全幅掩膜，ids 存放每个像素的标签。
std::vector<std::int32_t> ids(W * H);
std::vector<hc::Component> stats(2048);
hc::LabelView labels{ids.data(), W, H, W * sizeof(std::int32_t)};
std::size_t count = 0;
check(hc::connectedComponentsWithStats(clean, labels, stats.data(),
                                       stats.size(), count, ws, 8));
```

两边都使用 8 连通，OpenCV 使用 `CCL_WU`。计时从已有掩膜开始，前面的颜色筛选和闭开不计入。全图得到 **1,952 个前景连通域**，标签图、外接框、像素数和质心均与 OpenCV 一致。

`count` 包含背景，前景数量为 `count - 1`。从 `stats[1]` 开始，读取 `box`、`pixels` 和 `centroid`。这里的面积是前景像素数，案例一的面积按轮廓几何计算。

## 算子级性能对比

在 X5 上对照 OpenCV 单独测量了 **39 组算子与输入**。无额外负载时，hc_cv 有 38 组耗时更低，各组加速比的中位数为 **1.94×**。同时运行四线程模拟业务时，39 组耗时均更低，加速比中位数为 **2.03×**。

两库均用单线程，表中为 **OpenCV → hc_cv** 的耗时中位数，括号内为 OpenCV 耗时除以 hc_cv 耗时。全图尺寸为 2448×2048，缩放项标注输入尺寸，输出均为全图。形态学操作使用 3×3 十字核。

| hc_cv 算子与输入 | 无额外负载（ms） | 四线程模拟业务（ms） |
|---|---:|---:|
| `cvtColor` · BGR → HSV | 77.867 → **37.783**（2.06×） | 77.668 → **37.792**（2.06×） |
| `inRange` · HSV 单区间 | 30.880 → **4.533**（6.81×） | 31.072 → **4.823**（6.44×） |
| `cvtColor` · 紧密排列的 NV12 → 灰度 | 1.063 → **1.077**（0.99×） | 1.572 → **1.543**（1.02×） |
| `threshold` · U8 二值化，阈值 96 | 1.889 → **1.691**（1.12×） | 1.994 → **1.837**（1.09×） |
| `thresholdToMask` · INT8 分数图 | 4.056 → **1.604**（2.53×） | 4.717 → **1.693**（2.79×） |
| `morphologyEx` · 开运算 | 15.495 → **8.720**（1.78×） | 16.455 → **8.848**（1.86×） |
| `resize` · 最近邻，612×512 输入 | 15.338 → **2.463**（6.23×） | 15.412 → **3.248**（4.75×） |
| `findContours` · 外轮廓，`ContourBuffer` | 19.500 → **5.025**（3.88×） | 21.933 → **5.362**（4.09×） |
| `connectedComponentsWithStats` · 8 连通 | 118.591 → **13.051**（9.09×） | 118.750 → **13.816**（8.60×） |

紧密排列的 NV12 转灰度主要是复制 Y 平面，两库耗时接近，无额外负载时 OpenCV 略快。案例三的连通域统计只调用一个算子，因此与表中最后一行是同一组数据。

<details>
<summary>展开其余 30 组对照，含颜色转换、掩膜、形态学、缩放、分割和轮廓几何</summary>

### 颜色转换与掩膜

| hc_cv 算子与输入 | 无额外负载（ms） | 四线程模拟业务（ms） |
|---|---:|---:|
| `cvtColor` · NV12 → BGR | 54.880 → **22.878**（2.40×） | 58.191 → **25.530**（2.28×） |
| `cvtColor` · BGR → 灰度 | 22.497 → **7.732**（2.91×） | 22.360 → **7.798**（2.87×） |
| `cvtColor` · 灰度 → BGR | 2.851 → **2.471**（1.15×） | 3.022 → **2.592**（1.17×） |
| `bitwise_and` · U8 | 2.612 → **2.417**（1.08×） | 3.215 → **2.932**（1.10×） |
| `bitwise_or` · U8 | 2.548 → **2.401**（1.06×） | 3.108 → **2.802**（1.11×） |
| `bitwise_not` · U8 | 1.554 → **1.363**（1.14×） | 1.733 → **1.532**（1.13×） |
| `countNonZero` · 二值掩膜 | 1.756 → **1.434**（1.22×） | 1.832 → **1.503**（1.22×） |
| `boundingRect` · 二值掩膜 | 0.853 → **0.030**（28.55×） | 1.444 → **0.031**（46.52×） |

NV12 转 BGR 对照 OpenCV 的 `cvtColorTwoPlane`。掩膜版 `boundingRect` 只搜索可能扩大外接框的区域，前景越早覆盖左右边界，可跳过的扫描越多。该项加速比取决于前景分布。

### 形态学与缩放

| hc_cv 算子与输入 | 无额外负载（ms） | 四线程模拟业务（ms） |
|---|---:|---:|
| `erode3x3` · 腐蚀 | 7.856 → **4.061**（1.93×） | 8.304 → **4.085**（2.03×） |
| `dilate3x3` · 膨胀 | 7.813 → **4.093**（1.91×） | 8.290 → **4.089**（2.03×） |
| `morphologyEx` · 腐蚀 | 7.833 → **4.095**（1.91×） | 8.374 → **4.128**（2.03×） |
| `morphologyEx` · 膨胀 | 7.843 → **4.095**（1.92×） | 8.349 → **4.168**（2.00×） |
| `morphologyEx` · 闭运算 | 15.528 → **8.729**（1.78×） | 16.521 → **8.849**（1.87×） |
| `resize` · 双线性，612×512 输入 | 21.746 → **5.153**（4.22×） | 21.832 → **6.220**（3.51×） |
| `resize` · 双线性，1224×1024 输入 | 30.397 → **7.351**（4.13×） | 30.094 → **7.604**（3.96×） |
| `resize` · 双线性，685×577 输入 | 22.908 → **7.978**（2.87×） | 22.831 → **8.938**（2.55×） |

### 分割掩膜、连通域与轮廓提取

| hc_cv 算子与输入 | 无额外负载（ms） | 四线程模拟业务（ms） |
|---|---:|---:|
| `classToMask` · 7 类标签图中选类别 3 | 3.323 → **2.746**（1.21×） | 3.678 → **2.814**（1.31×） |
| `thresholdToMask` · FP32 分数图 | 9.489 → **4.904**（1.94×） | 10.047 → **5.578**（1.80×） |
| `connectedComponents` · 8 连通 | 36.878 → **9.360**（3.94×） | 37.440 → **9.778**（3.83×） |
| `findContours` · 外轮廓，`PolygonBuffer` | 19.469 → **5.152**（3.78×） | 21.459 → **5.371**（4.00×） |
| `findContours` · 含孔洞和层级 | 19.335 → **7.371**（2.62×） | 22.870 → **8.064**（2.84×） |

`classToMask` 和 `thresholdToMask` 对照 OpenCV 的 `compare`。本次 INT8 量化参数下，阈值判断等价于 `q > 0`。两项连通域测试均用 `CCL_WU` 作为 OpenCV 对照，轮廓提取均用 `CHAIN_APPROX_SIMPLE`。

### 轮廓几何与填充

每行计时覆盖同一帧筛选出的 **1,239 条轮廓**。逐条调用的算子记录整批总耗时，不含轮廓提取和面积筛选。

| hc_cv 算子与输入 | 无额外负载（ms） | 四线程模拟业务（ms） |
|---|---:|---:|
| `boundingRect` · 轮廓点集 | 0.445 → **0.092**（4.86×） | 0.476 → **0.097**（4.88×） |
| `arcLength` · 闭合轮廓周长 | 0.780 → **0.537**（1.45×） | 0.930 → **0.541**（1.72×） |
| `contourArea` · 轮廓面积 | 0.592 → **0.225**（2.63×） | 0.716 → **0.227**（3.16×） |
| `pointPolygonTest` · 每条轮廓测 1 个点的有符号距离 | 1.025 → **0.558**（1.84×） | 1.153 → **0.585**（1.97×） |
| `convexHull` · 凸包 | 2.563 → **1.813**（1.41×） | 2.649 → **1.826**（1.45×） |
| `minAreaRect` · 最小面积旋转矩形 | 7.139 → **5.222**（1.37×） | 7.301 → **5.268**（1.39×） |
| `approxPolyDP` · 逐条简化，ε = 0.5 px | 4.514 → **1.991**（2.27×） | 4.628 → **2.022**（2.29×） |
| `perspectiveTransform` · 一次变换全部顶点 | 0.735 → **0.332**（2.22×） | 0.739 → **0.331**（2.23×） |
| `fillPoly` · 一次填充全部轮廓 | 6.551 → **4.189**（1.56×） | 7.281 → **4.834**（1.51×） |

</details>

[单算子测试代码](tests/operators.cpp)中列出了每项的输入、参数和 OpenCV 对照调用。

## 接入与复测

- **内存**　视图借用调用方的缓冲区，步长以字节计。上面示例使用紧密排列的数据，带行填充的相机图像需传入实际步长。输出空间不足时，按接口返回的所需容量扩容后重试，见[完整示例](examples/tasks.cpp)。
- **并发**　每个并发调用独占一个 `Workspace`。线程数包含调用线程。多路视频可先从每路单线程开始，再根据延迟和其他业务负载调整。
- **测试条件**　两个库均预热 2 次，交替测量 9 次取中位数。模拟业务有 4 个线程，每个线程以 50 Hz 运行。分割分数由合成掩膜生成。计时不含相机采集、模型推理、输入准备和输出核验。详见 [X5 性能对比报告](docs/hc_cv_v8_vs_OpenCV_X5.pdf)。

<details>
<summary>从源码编译或接入 CMake 工程</summary>

执行 `./build.sh` 生成 X5 的 `lib/libhc_cv.so`。脚本支持板上编译和 AArch64 交叉编译，也可用 `HC_CV_CONTAINER` 指定已启动的编译容器。使用上层 CMake 工程时可直接链接目标。

```cmake
add_subdirectory(Efficient_hc_cv)
target_link_libraries(your_target PRIVATE hc_cv::hc_cv)
```

在开发机编译当前平台的库、运行示例与回归测试，可执行以下命令。产物写入 `build/native`，不覆盖随工程提供的 X5 库。

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release \
    -DHC_CV_TESTS=ON -DHC_CV_EXAMPLES=ON
cmake --build build/native --parallel 4
./build/native/hc_cv_tasks
(cd build/native && ctest --output-on-failure)
cmake --install build/native --prefix "$PWD/build/sdk" --strip
```

</details>

<details>
<summary>复现案例图片对应的整帧结果</summary>

在 X5 上编译好 `build/tasks` 后，可用 Python、NumPy 和 cv2 重新生成固定种子的测试帧。

```sh
(cd build && python3 ../tests/stress_frames.py)
./build/tasks build/field.nv12
```

对照实现见[分割后处理](tests/pipelines.cpp)和[颜色筛选、连通域统计](tests/operators.cpp)。[完整复测脚本](scripts/compare-v8-x5.sh)还需要 OpenCV C++ 开发包，包含不限速并发压测，请在允许占用 CPU 的时段执行。

</details>
