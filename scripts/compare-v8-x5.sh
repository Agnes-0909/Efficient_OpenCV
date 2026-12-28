#!/bin/sh
# Rebuild the test tools on X5. Run from the repo root in a suitable test window.
set -eu
out=$(mktemp -d "$PWD/build-v8-pair.XXXXXXXX")
echo "Results in $out"
ln -s "$PWD/lib" "$out/lib"
ln -s "$PWD/include" "$out/include"
for name in operators pipelines; do
    nice -n 10 "${CXX:-g++}" -O2 -std=c++17 -mtune=cortex-a55 -Iinclude -I/usr/include/opencv4 \
        "tests/$name.cpp" -Llib -lhc_cv -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -o "$out/$name"
done
for name in pressure compare; do
    set --
    if test "$name" = compare; then
        set -- -DHC_PRESSURE_COMPARE -I/usr/include/opencv4 -lopencv_imgcodecs -lopencv_imgproc -lopencv_core
    fi
    nice -n 10 "${CXX:-g++}" -O3 -std=c++17 -march=armv8-a+simd -mtune=cortex-a55 -pthread \
        -Iinclude tests/pressure.cpp -Llib -lhc_cv "$@" -o "$out/$name"
done
root=$PWD
cd "$out"
nice -n 10 python3 "$root/tests/stress_frames.py"
{
    date -Is
    nproc
    cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor
    sha256sum lib/libhc_cv.so include/hc_cv.h field.nv12
    ldd operators | grep opencv
} > run.info
sha256sum pressure operators pipelines compare > tools.sha256
for stage in quiet busy; do
    sh "$root/scripts/paired-v8-x5.sh" "$stage"
done
sh "$root/scripts/concurrent-v8-x5.sh"
python3 "$root/scripts/merge-v8-comparison.py" "$out"
