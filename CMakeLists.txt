cmake_minimum_required(VERSION 3.16)
project(hc_cv VERSION 8 LANGUAGES CXX)

option(HC_CV_SCALAR "Disable explicit ARM SIMD instructions" OFF)
option(HC_CV_TESTS "Build self-contained tests" OFF)
option(HC_CV_EXAMPLES "Build usage examples" OFF)

find_package(Threads REQUIRED)
add_library(hc_cv SHARED
    src/core.cpp
    src/color.cpp
    src/morph.cpp
    src/contours.cpp
    src/tensor.cpp
    src/geometry.cpp
    src/components.cpp
)
add_library(hc_cv::hc_cv ALIAS hc_cv)
target_compile_features(hc_cv PUBLIC cxx_std_17)
target_include_directories(hc_cv PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_options(hc_cv PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(hc_cv PRIVATE Threads::Threads)
set_target_properties(hc_cv PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)

if(HC_CV_SCALAR)
    target_compile_definitions(hc_cv PRIVATE HC_CV_SCALAR)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(exports "${CMAKE_CURRENT_SOURCE_DIR}/src/exports.map")
    target_link_options(hc_cv PRIVATE -Wl,--no-undefined "-Wl,--version-script=${exports}")
    set_property(TARGET hc_cv APPEND PROPERTY LINK_DEPENDS "${exports}")
endif()

install(TARGETS hc_cv LIBRARY DESTINATION lib)
install(FILES include/hc_cv.h DESTINATION include)

if(HC_CV_EXAMPLES)
    add_executable(hc_cv_polygons examples/polygons.cpp)
    target_link_libraries(hc_cv_polygons PRIVATE hc_cv)
    add_executable(hc_cv_tasks examples/tasks.cpp)
    target_link_libraries(hc_cv_tasks PRIVATE hc_cv)
endif()

if(HC_CV_TESTS)
    enable_testing()
    foreach(test IN ITEMS standalone concurrency fastpaths projected)
        add_executable(hc_cv_${test} tests/${test}.cpp)
        target_link_libraries(hc_cv_${test} PRIVATE hc_cv Threads::Threads)
        add_test(NAME ${test} COMMAND hc_cv_${test})
    endforeach()
endif()
