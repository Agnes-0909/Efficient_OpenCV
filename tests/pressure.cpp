// Linux only. An independent process models a 50 Hz multithreaded application.
// Only the optional comparison build links OpenCV. X5 split
// mode changes only this test's own CPU masks before creating workers.
#ifdef HC_PRESSURE_COMPARE
#include "support.h"
#else
#include "rules.h"
#endif
#include <algorithm>
#include <cerrno>
#include <string>
#include <new>
#include <array>
#include <atomic>
#include <cmath>
#include <mutex>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <sys/wait.h>
#include <sys/prctl.h>
#include <unistd.h>
#include <signal.h>
#include <sched.h>
#include <time.h>

using namespace std;
namespace hc = hc_cv;
using ns = int64_t;
constexpr ns second = 1000000000, period = second / 50;
constexpr int W = 2448, H = 2048, N = W * H;
static ns now(clockid_t id = CLOCK_MONOTONIC) {
    timespec t{};
    clock_gettime(id, &t);
    return t.tv_sec * second + t.tv_nsec;
}
static void until(ns when) {
    timespec t{when / second, when % second};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, nullptr) == EINTR) {
    }
}
static void require(bool b) {
    if (!b)
        throw runtime_error("stress check failed");
}
#ifndef HC_PRESSURE_COMPARE
static void check(hc::Status s) {
    if (s != hc::Status::Ok)
        throw runtime_error(hc::statusString(s));
}
#endif
static long rss() {
    ifstream f("/proc/self/statm");
    long virt = 0, resident = 0;
    f >> virt >> resident;
    return resident * (sysconf(_SC_PAGESIZE) / 1024);
}
// The X5 exposes DDR as zone 0 and CPU as zone 1.
static int sensor(const char* path) {
    int value = -1;
    ifstream(path) >> value;
    return value;
}
static int ddrTemp() {
    return sensor("/sys/class/thermal/thermal_zone0/temp");
}
static int cpuTemp() {
    return sensor("/sys/class/thermal/thermal_zone1/temp");
}
static int frequency() {
    return sensor("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq");
}
struct Record {
    vector<ns> latency;
    int64_t skipped = 0, late = 0, errors = 0;
    ns finish = 0;
    void add(ns elapsed, ns budget) {
        latency.push_back(elapsed);
        if (budget && elapsed > budget)
            ++late;
    }
};
struct Stats {
    int64_t completed = 0, miss = 0, skipped = 0, errors = 0;
    double p50 = 0, p95 = 0, p99 = 0, worst = 0, rate = 0;
};
static Stats summarize(const vector<Record>& results, ns start, ns end) {
    vector<ns> all;
    Stats v;
    for (auto& r : results) {
        all.insert(all.end(), r.latency.begin(), r.latency.end());
        v.miss += r.late + r.skipped;
        v.skipped += r.skipped;
        v.errors += r.errors;
        end = max(end, r.finish);
    }
    if (all.empty())
        return v;
    sort(all.begin(), all.end());
    auto q = [&](int p) { return all[(p * all.size() - 1) / 100] * 1e-6; };
    v.p50 = q(50);
    v.p95 = q(95);
    v.p99 = q(99);
    v.worst = q(100);
    v.completed = all.size();
    v.rate = all.size() * double(second) / (end - start);
    return v;
}
struct Sync {
    atomic<int> ready{0};
    atomic<ns> start{0};
    Stats business{};
};
static_assert(atomic<ns>::is_always_lock_free && atomic<int>::is_always_lock_free);
static ns joinStart(Sync& sync) {
    sync.ready.fetch_add(1);
    while (!sync.start.load())
        usleep(1000);
    auto t = sync.start.load();
    until(t);
    return t;
}
// Fixed work, not a busy loop that ends after a wall-clock budget. The two
// working sets model L1-resident arithmetic and sequential memory traffic.
struct Job {
    vector<uint32_t> buf;
    explicit Job(bool memory) : buf(memory ? 524288 : 4096, 0x31415926u) {}
    void run(int passes) {
        for (int i = 0; i < passes; i++) {
            for (auto& x : buf)
                x = (x * 1664525u + 1013904223u) ^ (x >> 7);
            asm volatile("" ::: "memory");
        }
    }
};
static int calibrate(bool memory) {
    Job job(memory);
    int passes = 1;
    for (;;) {
        auto start = now(CLOCK_THREAD_CPUTIME_ID);
        job.run(passes);
        auto elapsed = now(CLOCK_THREAD_CPUTIME_ID) - start;
        if (elapsed >= 15000000)
            return max(1, int(llround(passes * 7000000.0 / elapsed)));
        passes *= 2;
    }
}
static void background(Sync& sync, int seconds, int workers, int cpu, int mem) {
    vector<Record> logs(workers);
    vector<thread> group;
    for (int id = 0; id < workers; id++)
        group.emplace_back([&, id] {
            Job task(id & 1);
            auto& log = logs[id];
            log.latency.reserve(seconds * 50 + 1);
            int size = id & 1 ? mem : cpu;
            task.run(size);
            auto start = joinStart(sync);
            auto stop = start + seconds * second;
            auto due = start + id * period / workers;
            while (due < stop) {
                until(due);
                ns t = now();
                // Skip already expired jobs, counting every missed release.
                while (due < stop && due + period <= t) {
                    log.skipped++;
                    due += period;
                }
                if (due >= stop)
                    break;
                task.run(size);
                log.finish = now();
                log.add(log.finish - due, period);
                due += period;
            }
        });
    for (auto& t : group)
        t.join();
    auto t = sync.start.load();
    sync.business = summarize(logs, t, t + seconds * second);
}
enum class Path { Split, NV12, Binary, Bgr, S8, S8x4, F32 };
static Path selectPath() {
    const char* env = getenv("HC_STRESS_PATH");
    string name = env ? env : "split";
    if (name == "split")
        return Path::Split;
    if (name == "nv12")
        return Path::NV12;
    if (name == "binary")
        return Path::Binary;
    if (name == "bgr")
        return Path::Bgr;
    if (name == "s8")
        return Path::S8;
    if (name == "s8x4")
        return Path::S8x4;
    if (name == "f32")
        return Path::F32;
    throw runtime_error("unknown HC_STRESS_PATH");
}
struct Frame {
    Path path = Path::Split;
    vector<hc::u8> data;
    hc::NV12View image() const { return {data.data(), data.data() + N, W, H, W, W}; }
};
struct Result {
    vector<hc::u8> mask = vector<hc::u8>(N);
    vector<hc::Polygon> shapes = vector<hc::Polygon>(8192);
    vector<hc::Point> points = vector<hc::Point>(100000);
    size_t count = 0, vertices = 0;
    bool hasMask = false;
    bool process(const Frame& frame, const hc::ColorLUT& lut, hc::Workspace& ws) {
        hc::ImageView dst{mask.data(), W, H, W};
        hc::PolygonBuffer out{shapes.data(), shapes.size(), points.data(), points.size()};
        hc::PolygonOptions opt{.5, 20};
        hasMask = frame.path == Path::Split;
        hc::Status s;
        switch (frame.path) {
        case Path::Split:
            s = hc::nv12ToMaskCloseOpen3x3(frame.image(), dst, lut, ws);
            if (s == hc::Status::Ok)
                s = hc::maskToPolygons(dst, out, ws, opt);
            break;
        case Path::NV12:
            s = hc::nv12CloseOpenToPolygons(frame.image(), lut, out, ws, opt);
            break;
        case Path::Binary:
            s = hc::binaryCloseOpenToPolygons({frame.data.data(), W, H, W}, out, ws, opt);
            break;
        case Path::Bgr:
            s = hc::bgrCloseOpenToPolygons({frame.data.data(), W, H, 3 * W, 3}, rules, out, ws, opt);
            break;
        default: {
            const int scale = frame.path == Path::S8x4 ? 4 : 1;
            auto type = frame.path == Path::F32 ? hc::ScalarType::F32 : hc::ScalarType::S8;
            hc::TensorView t{frame.data.data(), W / scale, H / scale, 1, type, hc::Layout::NCHW};
            s = hc::thresholdCloseOpenToPolygons(t, 0, W, H, out, ws, opt);
            break;
        }
        }
        if (s != hc::Status::Ok)
            return false;
        count = out.size;
        vertices = out.point_size;
        return true;
    }
    bool equals(const Result& b, bool full) const {
        if (count != b.count || vertices != b.vertices)
            return false;
        for (size_t i = 0; i < count; i++) {
            auto& p = shapes[i];
            auto& q = b.shapes[i];
            if (p.area != q.area || p.class_id != q.class_id || p.hole != q.hole ||
                p.parent != q.parent || p.offset != q.offset || p.count != q.count ||
                p.box.x != q.box.x || p.box.y != q.box.y || p.box.width != q.box.width ||
                p.box.height != q.box.height)
                return false;
        }
        for (size_t i = 0; i < vertices; i++)
            if (points[i].x != b.points[i].x || points[i].y != b.points[i].y)
                return false;
        return !full || !hasMask || mask == b.mask;
    }
};
struct Fixture {
    hc::ColorLUT lut;
    Frame frames[2];
    Result gold[2];
    explicit Fixture(const char* path) {
        const auto pathId = selectPath();
        check(lut.build(rules));
        for (auto& f : frames)
            f.data.resize(N * 3 / 2);
        ifstream file(path, ios::binary);
        file.read((char*)frames[0].data.data(), N * 3 / 2);
        require(bool(file));
        for (int i = 0; i < H + H / 2; i++) {
            int j = i < H ? H - 1 - i : 2 * H + H / 2 - 1 - i;
            memcpy(frames[1].data.data() + i * W, frames[0].data.data() + j * W, W);
        }
        hc::Workspace ws;
        check(ws.prepare(W, H, 1, true));
        // Ground truth is the single-thread materialized pipeline. Convert
        // the benchmark inputs once before starting any timed workers.
        for (int i = 0; i < 2; ++i) {
            auto& f = frames[i];
            auto& g = gold[i];
            if (pathId != Path::S8x4)
                require(g.process(f, lut, ws) && g.count > 0);
            if (pathId == Path::Bgr) {
                vector<hc::u8> bgr(3 * N);
                check(hc::cvtColor(f.image(), {bgr.data(), W, H, 3 * W, 3}, hc::ColorCode::NV122BGR));
                f.data.swap(bgr);
            } else if (pathId != Path::Split && pathId != Path::NV12) {
                vector<hc::u8> raw(N);
                check(hc::nv12ToMask(f.image(), {raw.data(), W, H, W}, lut, &ws));
                if (pathId == Path::S8x4) {
                    vector<hc::u8> small(N / 16);
                    hc::ImageView low{small.data(), W / 4, H / 4, W / 4};
                    check(hc::resize({raw.data(), W, H, W}, low, hc::Interpolation::Nearest, ws));
                    hc::ImageView clean{g.mask.data(), W / 4, H / 4, W / 4};
                    check(hc::binaryCloseOpen3x3(low, clean, ws));
                    hc::PolygonBuffer buf{g.shapes.data(), g.shapes.size(), g.points.data(),
                                          g.points.size()};
                    check(hc::resizeMaskToPolygons(clean, W, H, buf, ws, {.5, 20}));
                    g.count = buf.size;
                    g.vertices = buf.point_size;
                    require(g.count > 0);
                    raw.swap(small);
                }
                if (pathId == Path::F32) {
                    f.data.resize(N * sizeof(float));
                    for (int j = 0; j < N; ++j) {
                        float value = raw[j] ? 1.f : -1.f;
                        memcpy(f.data.data() + j * sizeof(value), &value, sizeof(value));
                    }
                } else {
                    if (pathId != Path::Binary)
                        for (auto& v : raw)
                            v = v ? 1 : 255;
                    f.data.swap(raw);
                }
            }
            f.path = pathId;
        }
        cerr << "reference rings " << gold[0].count << " " << gold[1].count << ", vertices "
             << gold[0].vertices << " " << gold[1].vertices << endl;
    }
};
// Optional application-side admission control for synchronized cameras.
// A token covers a whole frame through polygon extraction, never a stage.
// Each caller still owns its private workspace. Waiting counts as latency.
struct Gate {
    mutex lock;
    condition_variable available;
    int slots;
    explicit Gate(int count) : slots(count) {}
    template <class F> bool run(F work) {
        unique_lock<mutex> guard(lock);
        available.wait(guard, [&] { return slots > 0; });
        --slots;
        guard.unlock();
        bool ok = work();
        guard.lock();
        ++slots;
        guard.unlock();
        available.notify_one();
        return ok;
    }
};
#ifdef HC_PRESSURE_COMPARE
#include "pressure_opencv.h"
#else
using TimedResult = Result;
static constexpr bool useOpenCV = false;
#endif
struct Stream {
    hc::Workspace ws;
    Frame frames[2];
    TimedResult out;
    Record log;
    explicit Stream(Fixture& f, int threads, int seconds) {
        if (!useOpenCV)
            check(ws.prepare(W, H, threads, true));
        log.latency.reserve(seconds * 200 + 100);
        for (int i = 0; i < 2; i++) {
            frames[i] = f.frames[i];
            require(out.process(frames[i], f.lut, ws) && out.equals(f.gold[i], true));
        }
    }
    void run(Sync& sync, Fixture& f, int id, int streams, int seconds, int fps, bool aligned,
             Gate* gate) {
        ns start = joinStart(sync), end = start + seconds * second;
        ns budget = fps ? second / fps : 0, due = start + (aligned ? 0 : (id * budget) / streams);
        int seq = id;
        while (budget ? due < end : now() < end) {
            if (budget) {
                until(due);
                auto t = now();
                while (due < end && due + budget <= t) {
                    due += budget;
                    log.skipped++;
                }
                if (due >= end)
                    break;
            }
            int k = seq & 1;
            auto t = now();
            if (!budget && t >= end)
                break;
            auto process = [&] { return out.process(frames[k], f.lut, ws); };
            bool ok = gate ? gate->run(process) : process();
            log.finish = now();
            log.add(log.finish - (budget ? due : t), budget);
            if (!ok || !out.equals(f.gold[k], (seq % 31) == 0))
                log.errors++;
            ++seq;
            due += budget;
        }
    }
};
static void pinGroup(int first) {
    cpu_set_t cpus, actual;
    CPU_ZERO(&cpus);
    for (int i = first; i < first + 4; i++)
        CPU_SET(i, &cpus);
    require(sched_setaffinity(0, sizeof(cpus), &cpus) == 0);
    require(sched_getaffinity(0, sizeof(actual), &actual) == 0 && CPU_EQUAL(&cpus, &actual));
}
static void scenario(Fixture& f, int seconds, int streams, int threads, int workers, int fps, int cpu,
                     int mem, bool aligned, bool split, bool limited) {
    require(seconds >= 1 && seconds <= 3600 && streams >= 0 && streams <= 8 && threads > 0 &&
            threads <= 8 && workers >= 0 && workers <= 8 && fps >= 0 && fps <= 100);
    void* addr = mmap(nullptr, sizeof(Sync), PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_SHARED, -1, 0);
    require(addr != MAP_FAILED);
    auto& sync = *new (addr) Sync();
    // Fork only while single threaded. All prior workspace workers are joined.
    pid_t child = -1;
    if (workers) {
        auto owner = getpid();
        child = fork();
        require(child != -1);
        if (!child) {
            prctl(PR_SET_PDEATHSIG, SIGTERM);
            if (getppid() != owner)
                _exit(2);
            if (split)
                pinGroup(0);
            background(sync, seconds, workers, cpu, mem);
            _exit(0);
        }
    }
    if (split)
        pinGroup(4);
#ifdef HC_PRESSURE_COMPARE
    if (useOpenCV) {
        cv::setNumThreads(threads);
        cerr << "OpenCV " << CV_VERSION << " getNumThreads=" << cv::getNumThreads() << endl;
    }
#endif
    Gate gate(max(1, 4 / threads));
    vector<unique_ptr<Stream>> cv;
    vector<thread> callers;
    for (int i = 0; i < streams; i++)
        cv.emplace_back(make_unique<Stream>(f, threads, seconds));
    for (int i = 0; i < streams; i++)
        callers.emplace_back([&, i] {
            cv[i]->run(sync, f, i, streams, seconds, fps, aligned, limited ? &gate : nullptr);
        });
    auto timeout = now() + 30 * second;
    while (sync.ready.load() != workers + streams) {
        if (now() > timeout) {
            cerr << "start barrier timeout" << endl;
            _exit(4);
        }
        usleep(1000);
    }
    auto start = now() + 50000000;
    auto resident = rss(), peak = resident;
    int maxCpu = cpuTemp(), maxDdr = ddrTemp(), minKhz = INT32_MAX;
    require(maxCpu > 0 && maxDdr > 0);

    auto ticks = now(CLOCK_PROCESS_CPUTIME_ID);
    sync.start.store(start);
    for (int s = 1; s <= seconds; s++) {
        until(start + s * second);
        peak = max(peak, rss());
        int currentCpu = cpuTemp(), currentDdr = ddrTemp(), khz = frequency();
        require(currentCpu > 0 && currentDdr > 0);
        maxCpu = max(maxCpu, currentCpu);
        maxDdr = max(maxDdr, currentDdr);
        minKhz = min(minKhz, khz);
        if (s % 15 == 0 || s == seconds)
            cerr << "elapsed_s=" << s << " rss_KiB=" << rss() << " cpu_mC=" << currentCpu
                 << " ddr_mC=" << currentDdr << " cpu_kHz=" << khz << endl;
        if (max(maxCpu, maxDdr) >= 82000) {
            cerr << "Temperature stop" << endl;
            _exit(5);
        }
    }
    for (auto& th : callers)
        th.join();
    auto cpuTime = now(CLOCK_PROCESS_CPUTIME_ID) - ticks;
    if (workers) {
        int rc = 0;
        require(waitpid(child, &rc, 0) == child && WIFEXITED(rc) && WEXITSTATUS(rc) == 0);
    }
    auto b = sync.business;
    vector<Record> logs;
    int64_t least = INT64_MAX, most = 0, mostMiss = 0;
    for (auto& s : cv) {
        auto& log = s->log;
        int64_t frames = log.latency.size();
        least = min(least, frames);
        most = max(most, frames);
        mostMiss = max(mostMiss, log.skipped + log.late);
        if (fps && second % fps == 0)
            require(frames + log.skipped == int64_t(seconds) * fps);
        logs.push_back(move(log));
    }
    auto a = summarize(logs, start, start + seconds * second);
    cout << seconds << "," << streams << "," << threads << "," << workers << "," << fps << ","
         << a.completed << "," << a.rate << "," << a.p50 << "," << a.p95 << "," << a.p99 << ","
         << a.worst << "," << a.miss << "," << a.skipped << "," << a.errors << "," << b.completed << ","
         << b.p50 << "," << b.p95 << "," << b.p99 << "," << b.worst << "," << b.miss << "," << b.skipped
         << "," << 100. * cpuTime / (seconds * second) << "," << resident << "," << peak << "," << rss()
         << "," << max(maxCpu, maxDdr) << "," << maxCpu << "," << maxDdr << "," << minKhz << ","
         << (streams ? least : 0) << "," << most << "," << mostMiss << endl;
    require(!a.errors && (!streams || a.completed) &&
            b.completed + b.skipped == workers * 50 * seconds);
    sync.~Sync();
    munmap(addr, sizeof(Sync));
}
int main(int argc, char** argv) try {
    if (argc == 2 && string(argv[1]) == "calibrate") {
        cout << calibrate(false) << " " << calibrate(true) << endl;
        return 0;
    }
    bool aligned = argc == 5 && string(argv[4]) == "aligned";
    bool split = argc == 5 && string(argv[4]) == "split";
    bool limited = argc == 5 && string(argv[4]) == "limited";
    require(argc == 4 || aligned || split || limited);
    int cpu = stoi(argv[2]), mem = stoi(argv[3]);
    require(cpu > 0 && mem > 0);
    Fixture f(argv[1]);
    cout << fixed << setprecision(3)
         << "seconds,streams,threads_per_stream,business_workers,target_hz_per_stream,frames,combined_"
            "fps,cv_p50_ms,cv_p95_ms,cv_p99_ms,cv_max_ms,cv_miss,cv_skipped,errors,jobs,biz_p50_ms,biz_"
            "p95_ms,biz_p99_ms,biz_max_ms,biz_miss,biz_skipped,cv_cpu_pct,rss_start_kib,rss_peak_kib,"
            "rss_end_kib,max_temp_mc,cpu_peak_mc,ddr_peak_mc,min_khz,min_frames,max_frames,max_stream_"
            "miss"
         << endl;
    int seconds, streams, threads, workers, fps;
    while (cin >> seconds >> streams >> threads >> workers >> fps) {
        scenario(f, seconds, streams, threads, workers, fps, cpu, mem, aligned || limited, split,
                 limited);
        // A parallel backend can keep worker threads alive. Do not fork again.
        if (useOpenCV)
            require((cin >> ws).eof());
    }
    return 0;
} catch (const exception& e) {
    cerr << e.what() << endl;
    return 1;
}
