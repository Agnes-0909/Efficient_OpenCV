#!/bin/sh
# Build the Linux/AArch64 release for RDK X5. Run from any directory.
set -eu
cd "$(dirname "$0")"
jobs=${JOBS:-4}
container=${HC_CV_CONTAINER:-c16dc2d0ef95}

build_x5() {
    set -- -DCMAKE_BUILD_TYPE=Release \
        "-DCMAKE_CXX_FLAGS=-march=armv8-a+simd -mtune=cortex-a55"
    if [ "$(uname -s)-$(uname -m)" != Linux-aarch64 ]; then
        set -- "$@" -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
            -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++
    fi
    cmake -S . -B build/x5 "$@"
    cmake --build build/x5 --parallel "$jobs"
    cmake --install build/x5 --prefix "$stage" --strip
}

mkdir -p lib
stage=$(mktemp -d "$PWD/lib/.x5.XXXXXXXX")
remote=
cleanup() {
    rm -rf "$stage"
    if [ -n "$remote" ]; then
        docker exec "$container" rm -rf "$remote"
    fi
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

if [ "${1:-}" = --local ]; then
    build_x5
elif [ -z "${HC_CV_CONTAINER:-}" ] && command -v cmake >/dev/null &&
    { [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ] || command -v aarch64-linux-gnu-g++ >/dev/null; }; then
    build_x5
else
    # Transfer just the build inputs. No host bind mount is required.
    remote=$(docker exec "$container" mktemp -d /tmp/hc_cv.XXXXXXXX)
    COPYFILE_DISABLE=1 tar --format=ustar -cf - CMakeLists.txt build.sh include src |
        docker exec -i -w "$remote" "$container" tar xf -
    docker exec -w "$remote" -e "JOBS=$jobs" "$container" sh build.sh --local
    docker cp "$container:$remote/lib" "$stage/"
fi
test -s "$stage/lib/libhc_cv.so"
mv -f "$stage/lib/libhc_cv.so" lib/libhc_cv.so
if [ "${1:-}" != --local ]; then
    echo "Built lib/libhc_cv.so for Linux AArch64"
fi
