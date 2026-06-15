// Copyright (c) 2025 Transformative Optics Corporation. All rights reserved.
#include "BA10_to_RGB16_kernel_function.h"
#include <math.h> // use math.h so this header works for C, C++ and CUDA

// Mask to get the upper 10 bits of a 16-bit value.  Must apply to all input values.
#define MASKU10(x) ((x) & 0xFFC0)

/*
 * This defines a function that converts from 10-bit RGB values stored left-justified in
 * unsigned 8-bit integer fields to values in the range 0-255.
 * The conversion coefficients to be used are passed in via the 'matrix' parameter.
 */

#define RGBConvert(rgb, out, matrix)\
{\
  /* Mask the lower 6 bits to avoid spurious 1's in those bits bleeding into the calculation. */\
  float r = (float)MASKU10(rgb[0]);\
  float g = (float)MASKU10(rgb[1]);\
  float b = (float)MASKU10(rgb[2]);\
\
  float rNew = r * matrix[0] + g * matrix[1] + b * matrix[2];\
  float gNew = r * matrix[3] + g * matrix[4] + b * matrix[5];\
  float bNew = r * matrix[6] + g * matrix[7] + b * matrix[8];\
\
  /* We must add 127.999 to the value rather than 0.4999 because we're dividing the rounding value by 256 as well. */\
  /* Round and clamp to the 16-bit range. */\
  out[0] = uint16_t(fmin(65535.0f, fmax(0.0f, rNew + 127.999f))) >> 8;\
  out[1] = uint16_t(fmin(65535.0f, fmax(0.0f, gNew + 127.999f))) >> 8;\
  out[2] = uint16_t(fmin(65535.0f, fmax(0.0f, bNew + 127.999f))) >> 8;\
}

// uint16_t width;  // Width of the input image in pixels
// uint16_t height; // Height of the input image in pixels

/* Single-color-per-pixel GRBG image with 10 bits stored in 16, left aligned. */
// uint16_t *inData;
// uint16_t inStridePixels; // Stride in pixels, not in bytes

/* 3 - color RGB 8 - bit output image.The output image is stored in BGR order
  for RGGB Bayer pattern input, and BGR order for BGGR Bayer pattern input. */
// uint8_t *outData;
// uint16_t outStridePixels; // Stride in pixels, not in bytes

/* The half-pixel location we are running on (in this case, there are half as many kernel runs as pixels
   in both X and Y, so each handles four pixels.  They must never go outside the image, so
   test in the calling code if needed. */
// uint16_t xh, yh;

// float *matrix; // Conversion matrix from RGB to white-balanced, color-converted RGB, a 3x3 matrix stored in a 1D array with 9 elements

// bool rotate180; // Whether to rotate the image 180 degrees during conversion. Should be a constant so that it
// can be optimized at compile time.  Switch at a higher level and make two calls to this function, setting the
// rotate180 as a constant in each.

#define BA10_to_BGR8_kernel(xh, yh, width, height, inData, inStridePixels, outData, outStrideBytes, matrix, rotate180)\
{\
    /* 2x2 array of 10-bit-in-16 RGB pixels indexed [x][y][color] that we are responsible for converting to. */\
    uint16_t rgbData[2][2][3];\
\
    BA10_to_RGB16(xh, yh, width, height, inData, inStridePixels, rgbData);\
\
    /* Convert the 10-bit RGB values to 8-bit color-converted, white-balanced values in the range 0-255. */\
    uint8_t rgbConverted[2][2][3];\
    for (int y = 0; y < 2; y++) {\
        for (int x = 0; x < 2; x++) {\
            RGBConvert(rgbData[x][y], rgbConverted[x][y], matrix);\
        }\
    }\
\
    int outOffset0;\
    int outOffsetDx;\
    int outOffsetp1;\
    if (rotate180) {\
      outOffset0 = ((height-1)-(yh<<1)) * outStrideBytes + ((width-1)-(xh<<1)) * 3;\
      outOffsetDx = -3; /* Flip the direction, writing the previous column */\
      outOffsetp1 = outOffset0 - outStrideBytes;  /* Flip the direction, writing the previous row */\
    } else {\
      outOffset0 = (yh<<1) * outStrideBytes + (xh<<1) * 3;\
      outOffsetDx = 3;\
      outOffsetp1 = outOffset0 + outStrideBytes;\
    }\
\
    /* Copy the converted values from the input image to the output image, */\
    /* handling the case where we are writing in BGR order (swap by channel index 2-c). */\
    for (int c = 0; c < 3; c++) {\
        outData[(outOffset0              ) + c] = rgbConverted[0][0][2-c];   /* Upper-left pixel */\
        outData[(outOffset0 + outOffsetDx) + c] = rgbConverted[1][0][2-c];   /* Upper-right pixel */\
        outData[(outOffsetp1             ) + c] = rgbConverted[0][1][2-c];   /* Lower-left pixel */\
        outData[(outOffsetp1+ outOffsetDx) + c] = rgbConverted[1][1][2-c];   /* Lower-right pixel */\
    }\
\
}
