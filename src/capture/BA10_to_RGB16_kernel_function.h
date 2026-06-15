// Copyright (c) 2025 Transformative Optics Corporation. All rights reserved.

/*
 * The BA10 Bayer image format is a 10 - bit raw Bayer format used in video capture,
 * particularly in Linux systems via the Video4Linux2(V4L2) API.  Its technical name is V4L2_PIX_FMT_SGRBG10,
 * and it represents a GRBG Bayer pattern with 10 bits per pixel, stored in 16 - bit little - endian words.
 * The lower 6 bits of each 16 - bit word are unused and typically set to zero.  The upper 10 bits have data.
 * Here's a quick breakdown:
 * -Pattern : GRBG(Green - Red on even rows, Blue - Green on odd rows)
 * - Bit depth : 10 bits per pixel
 * - Storage : Each pixel is stored in a 16 - bit word, with 6 high bits unused
 * - Byte order : Little - endian(least significant byte first
 */

// uint16_t width;  // Width of the image in pixels
// uint16_t height; // Height of the image in pixels

/* Single-color-per-pixel GRBG image with 10 bits stored in 16, left aligned. */
// uint16_t *inData;
// uint16_t inStridePixels; // Stride in pixels, not in bytes

/* Output 2x2 array of 10-bit-in-16 RGB pixels indexed [x][y][color] that we are responsible for converting to. */
// uint16_t *rgbData;

/* The half-pixel location we are running on (in this case, there are half as many kernel runs as pixels
   in both X and Y, so each handles four pixels.  They must never go outside the image, so
   test in the calling code if needed. */
// uint16_t xh, yh;

// Implements bilinear interpolation for a 2x2 block of GRBG pixels to produce
// an NV12 output image.  It includes an improvement where we estimate the brightness
// gradient magnitude in the X and Y directions to determine the order of the colors
// to average.
#define BA10_to_RGB16(xh, yh, width, height, inData, inStridePixels, rgbData)\
{\
    /* Are there any blocks of pixels in these directions from our block? */\
    bool left = xh > 0;\
    bool right = xh < (width>>1)-1;\
    bool up = yh > 0;\
    bool down = yh < (height>>1)-1;\
\
    /* Base offset for the input and image in each row, shifting left one for *2 */\
    /* n stands for negative and p for positive shift by rows. */\
    int inOffset0 = (yh<<1) * inStridePixels + (xh<<1);\
    int inOffsetn1 = inOffset0 - inStridePixels;\
    int inOffsetp1 = inOffset0 + inStridePixels;\
    int inOffsetp2 = inOffsetp1 + inStridePixels;\
\
    /* Copy the original sampled values from the input image to the output image, */\
    /* handling the case where we have a GRBG pattern and writing in RGB order. */\
    rgbData[0][0][1] = inData[inOffset0];       /* Upper-left green */\
    rgbData[1][0][0] = inData[inOffset0 + 1];   /* Upper-right red */\
    rgbData[0][1][2] = inData[inOffsetp1];      /* Lower-left blue */\
    rgbData[1][1][1] = inData[inOffsetp1 + 1];  /* Lower-right green */\
\
    /* Fill in the red values in the green pixels, which do not depend on gradient direction. */\
    /* Be sure not to read outside the image boundaries. */\
    uint32_t count = 1;\
    uint32_t c = uint32_t(inData[inOffset0 + 1]);\
    if (left) {\
        c += uint32_t(inData[inOffset0 - 1]);\
        count++;\
    }\
    rgbData[0][0][0] = uint16_t(c / count); \
\
    count = 1;\
    c = uint32_t(inData[inOffset0 + 1]);\
    if (down) {\
        c += uint32_t(inData[inOffsetp2 + 1]);\
        count++;\
    }\
    rgbData[1][1][0] = uint16_t(c / count); \
\
    /* Fill in the blue values in the green pixels, which do not depend on the gradient direction. */\
    /* Be sure not to read outside the image boundaries. */\
    count = 1;\
    c = uint32_t(inData[inOffsetp1    ]);\
    if (up) {\
        c += uint32_t(inData[inOffsetn1    ]);\
        count++;\
    }\
    rgbData[0][0][2] = uint16_t(c / count); \
\
    count = 1;\
    c = uint32_t(inData[inOffsetp1    ]);\
    if (right) {\
        c += uint32_t(inData[inOffsetp1 + 2]);\
        count++;\
    }\
    rgbData[1][1][2] = uint16_t(c / count) ;\
\
    /* Fill in the blue value in the red pixel, which does not depend on the gradient direction. */\
    /* Be sure not to read outside the image boundaries. */\
    count = 1;\
    c = uint32_t(inData[inOffsetp1    ]);\
    if (right) {\
        if (up) {\
            c += uint32_t(inData[inOffsetn1 + 2]);\
            count++;\
        }\
\
        c += uint32_t(inData[inOffsetp1 + 2]);\
        count++;\
    }\
    if (up) {\
        c += uint32_t(inData[inOffsetn1    ]);\
        count++;\
    }\
    rgbData[1][0][2] = uint16_t(c / count); \
\
    /* Fill in the red value in the blue pixel, which does not depend on the gradient direction. */\
    /* Be sure not to read outside the image boundaries. */\
    count = 1;\
    c = uint32_t(inData[inOffset0 + 1]);\
    if (left) {\
        if (down) {\
            c += uint32_t(inData[inOffsetp2 - 1]);\
            count++;\
        }\
\
        c += uint32_t(inData[inOffset0 - 1]);\
        count++;\
    }\
    if (down) {\
        c += uint32_t(inData[inOffsetp2 + 1]);\
        count++;\
    }\
    rgbData[0][1][0] = uint16_t(c / count); \
\
    /* Estimate the green gradient magnitude in X and Y directions by looking at the */\
    /* four green values away from the center of the 2x2 block in each direction. */\
    /* Be sure to clamp the values to the image boundaries, repeating the border value */\
    /* if needed so we keep a balance on the two sides. */\
    /* Note: No need to divide by 4 to average the values, as we are only comparing */\
    /* their relative magnitudes. */\
    /* Select the direction with the smallest gradient magnitude to average the colors. */\
    int dx = int(inData[inOffsetp1 + 1]) - int(inData[inOffset0    ]);\
    int dy = dx; /* We go from top to bottom, so the sign is the same */\
\
    if (left) {\
        dx -= int(inData[inOffsetp1 - 1]);\
    } else {\
        dx -= int(inData[inOffset0     ]);\
    }\
    if (right) {\
        dx += int(inData[inOffset0  + 2]);\
    } else {\
        dx += int(inData[inOffsetp1 + 1]);\
    }\
\
    if (up) {\
        dy -= int(inData[inOffsetn1 + 1]);\
    } else {\
        dy -= int(inData[inOffset0     ]);\
    }\
    if (down) {\
        dy += int(inData[inOffsetp2    ]);\
    } else {\
        dy += int(inData[inOffsetp1 + 1]);\
    }\
    bool horizontal = abs(dx) < abs(dy);\
\
    /* Average the green colors based on the direction of the smallest gradient magnitude to fill in */\
    /* green values not directly sampled.  Be sure not to read outside the image boundaries. */\
    if (horizontal) {\
        /* Fill in the green values in the red and blue pixels horizontally */\
        count = 1;\
        c = uint32_t(inData[inOffset0     ]);\
        if (right) {\
            c += uint32_t(inData[inOffset0  + 2]);\
            count++;\
        }\
        rgbData[1][0][1] = uint16_t(c / count); \
\
        count = 1;\
        c = uint32_t(inData[inOffsetp1 + 1]);\
        if (left) {\
            c += uint32_t(inData[inOffsetp1 - 1]);\
            count++;\
        }\
        rgbData[0][1][1] = uint16_t(c / count);\
\
    } else {\
        /* Fill in the green values in the red and blue pixels vertically */\
        count = 1;\
        c = uint32_t(inData[inOffsetp1 + 1]);\
        if (up) {\
            c += uint32_t(inData[inOffsetn1 + 1]);\
            count++;\
        }\
        rgbData[1][0][1] = uint16_t(c / count) ;\
\
        count = 1;\
        c = uint32_t(inData[inOffset0     ]);\
        if (down) {\
            c += uint32_t(inData[inOffsetp2    ]);\
            count++;\
        }\
        rgbData[0][1][1] = uint16_t(c / count);\
    }\
}
