// Copyright (c) 2025 Transformative Optics Corporation. All rights reserved.
#include "BA10_to_RGB16_kernel_function.h"
#include <math.h> // use math.h so this header works for C, C++ and CUDA

// Mask to get the upper 10 bits of a 16-bit value.  Must apply to all input values.
#define MASKU10(x) ((x) & 0xFFC0)

/*
 * This defines a function that converts from 10-bit RGB values stored left-justified in
 * unsigned 16-bit integer fields to floating-point YUV values clamped to the 16-bit range 0-65535.
 * The U and V values are encoded offset by half the range to keep them positive.
 * The conversion coefficients to be used are passed in via the 'matrix' parameter.
 */

#define RGB2YUV(rgb, yuv, matrix)\
{\
  /* Mask the lower 6 bits to avoid spurious 1's in those bits bleeding into the calculation. */\
  float r = (float)MASKU10(rgb[0]);\
  float g = (float)MASKU10(rgb[1]);\
  float b = (float)MASKU10(rgb[2]);\
\
  yuv[0] = fminf(65535.0f, fmaxf(0.0f, r * matrix[0] + g * matrix[1] + b * matrix[2]));\
  /* The offset of 32768 centers U and V in the 16-bit range. */\
  yuv[1] = fminf(65535.0f, fmaxf(0.0f, r * matrix[3] + g * matrix[4] + b * matrix[5] + 32768));\
  yuv[2] = fminf(65535.0f, fmaxf(0.0f, r * matrix[6] + g * matrix[7] + b * matrix[8] + 32768));\
}

// uint16_t width;  // Width of the input image in pixels
// uint16_t height; // Height of the input image in pixels

/* Single-color-per-pixel GRBG image with 10 bits stored in 16, left aligned. */
// uint16_t *inData;
// uint16_t inStridePixels; // Stride in pixels, not in bytes

/* NV12 format output image. The first block of width x height bytes stores the */
/* Y values, and the second block of width x height / 2 bytes stores the UV values. */
/* The UV values are interleaved and each is the average over a 2x2 block. */
// uint8_t *outDataY, *outDataUV;
// uint16_t strideY; // Stride (number of bytes per row) of the Y output image
// uint16_t strideUV; // Stride (number of bytes per row) of the UV output image
// float *matrix; // Conversion matrix from RGB to YUV, a 3x3 matrix stored in a 1D array with 9 elements

/* The half-pixel location we are running on (in this case, there are half as many kernel runs as pixels
   in both X and Y, so each handles four pixels.  They must never go outside the image, so
   test in the calling code if needed. */
// uint16_t xh, yh;

// bool rotate180; // Whether to rotate the image 180 degrees during conversion. Should be a constant so that it
// can be optimized at compile time.  Switch at a higher level and make two calls to this function, setting the
// rotate180 as a constant in each.

#define BA10_to_NV12_kernel(xh, yh, width, height, inData, inStridePixels, outDataY, strideYPixels, outDataUV, strideUVPixels,\
                            matrix, rotate180)\
{\
    /* 2x2 array of 10-bit-in-16 RGB pixels indexed [x][y][color] that we are responsible for converting to. */\
    uint16_t rgbData[2][2][3];\
\
    BA10_to_RGB16(xh, yh, width, height, inData, inStridePixels, rgbData);\
\
    /* Convert the 10-bit RGB values to floating-point YUV values in the 16-bit range 0-65535. */\
    /* The U and V values are offset by half the range to keep them positive. */\
    float yuv[2][2][3];\
    for (int y = 0; y < 2; y++) {\
        for (int x = 0; x < 2; x++) {\
            RGB2YUV(rgbData[x][y], yuv[x][y], matrix);\
        }\
    }\
\
    /* Write the Y values to the output image, which is in NV12 format, rounding and dividing by 4 (via shift). */\
    /* We must add 127.999 to the value rather than 1.999 because we're dividing the rounding value by 256 as well. */\
    /* Clamp to the range 0-63355 before converting to uint16_t to avoid pushing past the top when rounding. */\
    int yOffset0;\
    int offsetDx;\
    int yOffsetp1;\
    if (rotate180) {\
        yOffset0 = ((height-1)-(yh<<1)) * strideYPixels + ((width-1)-(xh<<1));\
        offsetDx = -1; /* Flip the direction, writing to the previous column */\
        yOffsetp1 = yOffset0 - strideYPixels; /* Flip the direction, writing to the previous row */\
    } else {\
        yOffset0 = (yh<<1) * strideYPixels + (xh<<1);\
        offsetDx = 1;\
        yOffsetp1 = yOffset0 + strideYPixels;\
    }\
    outDataY[yOffset0            ] = uint16_t(fmin(65535.0f,yuv[0][0][0] + 127.999f)) >> 8;\
    outDataY[yOffset0  + offsetDx] = uint16_t(fmin(65535.0f,yuv[1][0][0] + 127.999f)) >> 8;\
    outDataY[yOffsetp1           ] = uint16_t(fmin(65535.0f,yuv[0][1][0] + 127.999f)) >> 8;\
    outDataY[yOffsetp1 + offsetDx] = uint16_t(fmin(65535.0f,yuv[1][1][0] + 127.999f)) >> 8;\
\
    /* Compute the 4x4 average values for U and V, rounded and divided by 4 via shifting. */\
    /* We must add 127.999 to the value rather than 0.4999 because we're dividing the rounding value by 256 as well. */\
    uint8_t u = uint16_t(fmin(65535.0f,(yuv[0][0][1] + yuv[1][0][1] + yuv[0][1][1] + yuv[1][1][1]) * 0.25f + 127.999f)) >> 8;\
    uint8_t v = uint16_t(fmin(65535.0f,(yuv[0][0][2] + yuv[1][0][2] + yuv[0][1][2] + yuv[1][1][2]) * 0.25f + 127.999f)) >> 8;\
\
    /* Write the U and V values to the output image, interleaved. */\
    /* We skip the entire Y array and then move two pixels per pair of components. */\
    int uvOffset;\
    if (rotate180) {\
        uvOffset = ((height/2-1)-(yh)) * strideUVPixels * 2 + ((width/2-1)-(xh) << 1);\
    } else {\
        uvOffset = (yh * strideUVPixels * 2) + (xh << 1);\
    }\
    outDataUV[uvOffset    ] = u;\
    outDataUV[uvOffset + 1] = v;\
}
