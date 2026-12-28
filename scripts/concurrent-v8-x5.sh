#!/bin/sh
# Run in the benchmark directory on X5. One process per backend and case.
set -eu
export LD_LIBRARY_PATH="$PWD/lib"
out=concurrent
mkdir -p "$out"
echo 'run,path,engine,seconds,streams,setting,workers,hz' > "$out/runs.csv"
pair() {
    export HC_STRESS_PATH=$1
    spec="$2 4 $3 4 $4"
    for backend in $5; do
        export HC_PRESSURE_ENGINE="$backend"
        name="$1-$3-$4-$backend"
        echo "$name,$1,$backend,$2,4,$3,4,$4" >> "$out/runs.csv"
        date -Is > "$out/$name.log"
        echo "$spec" | nice -n 10 timeout 90 ./compare field.nv12 931 7 \
            > "$out/$name.csv" 2>> "$out/$name.log" || {
                cat "$out/$name.log" >&2
                exit 1
            }
        date -Is >> "$out/$name.log"
        echo "$name"
        tail -1 "$out/$name.csv"
    done
}
# Path, seconds, library thread setting, fps per stream (0 = unbounded), order.
pair nv12 20 1 10 'opencv v8'
pair s8 20 1 10 'v8 opencv'
pair s8x4 20 1 10 'opencv v8'
pair nv12 15 1 0 'v8 opencv'
pair s8 15 1 0 'opencv v8'
# Separate sensitivity check. OpenCV parallelism is process-wide.
pair nv12 20 2 10 'v8 opencv'
