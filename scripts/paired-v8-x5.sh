#!/bin/sh
# Run in the directory containing both benchmarks, the SDK and the NV12 frame.
set -eu
export LD_LIBRARY_PATH="$PWD/lib"
stage=$1
case "$stage" in
    quiet) ;;
    busy)
        echo '135 0 1 4 0' > bg.matrix
        nice -n 10 timeout 170 ./pressure field.nv12 931 7 < bg.matrix > bg.csv 2> bg.log &
        bg=$!
        # Wait past reference generation, warmup and barrier before benchmarking.
        sleep 6
        kill -0 "$bg"
        grep -q 'reference rings' bg.log
        ;;
    *) exit 1 ;;
esac
monitor() {
    date -Is
    cat /proc/loadavg /sys/class/thermal/thermal_zone[01]/temp
}
monitor > "$stage.info"
for bench in operators pipelines; do
    set -- field.nv12 9
    if test "$bench" = operators; then set -- "$@" --with-scores; fi
    nice -n 10 timeout 150 "./$bench" "$@" > "$stage-$bench.csv" 2> "$stage-$bench.log" || {
        cat "$stage-$bench.log" >&2
        exit 1
    }
    cat "$stage-$bench.log"
    monitor >> "$stage.info"
done
if test "$stage" = busy; then
    kill -0 "$bg"
    wait "$bg"
    cat bg.csv
fi
