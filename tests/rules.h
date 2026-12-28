#pragma once
#include "hc_cv.h"
inline const hc_cv::Range positive[] = {{{35, 96, 40}, {85, 255, 255}},
                                        {{31, 120, 80}, {34, 255, 245}},
                                        {{35, 70, 70}, {49, 95, 255}},
                                        {{50, 70, 151}, {85, 95, 255}}};
inline const hc_cv::Range negative[] = {{{35, 40, 130}, {47, 60, 210}},
                                        {{35, 40, 40}, {85, 69, 135}},
                                        {{35, 45, 40}, {41, 69, 68}},
                                        {{50, 70, 45}, {85, 95, 150}}};
inline const hc_cv::Rules rules{positive, 4, negative, 4};
