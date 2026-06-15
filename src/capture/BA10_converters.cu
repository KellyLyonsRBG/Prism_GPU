// Copyright (c) 2025 Transformative Optics Corporation. All rights reserved.

#include "BA10_converters.h"
#include "BA10_to_RGB8_kernel.h"
#include "BA10_to_BGR8_kernel.h"
#include "BA10_to_NV12_kernel.h"
#include <vector>
#include <array>

// Declare constant memory for transform matrices (visible to all kernels in this file)
__constant__ float d_combinedTransform_RGB8[9];
__constant__ float d_combinedTransform_BGR8[9];
__constant__ float d_combinedTransform_NV12[9];

std::array<float, 9> BA10_Converter::IdentityTransform = {
    1.0f, 0.0f, 0.0f,
    0.0f, 1.0f, 0.0f,
    0.0f, 0.0f, 1.0f
};

BA10_Converter::BA10_Converter(uint16_t width, uint16_t height, uint16_t stride,
  std::array<float, 9> colorTransform, std::array<float, 9> whiteBalance, bool rotate180)
  : m_width(width), m_height(height), m_stride(stride), m_colorTransform(colorTransform), m_whiteBalance(whiteBalance)
  , m_rotate180(rotate180)
  , m_useCUDA(true), m_cudaStream(nullptr)
{
  CombineMatrices();
}

BA10_Converter::~BA10_Converter()
{
  // No CUDA memory to free - using constant memory instead
}

void BA10_Converter::SetUseCUDA(bool useCUDA, cudaStream_t stream)
{
  m_useCUDA = useCUDA;
  m_cudaStream = stream;
}

void BA10_Converter::CombineMatrices()
{
  // Compute the combined color transform and white balance matrix.
  // This is done by multiplying the two 3x3 matrices together.
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      m_combinedTransform[row * 3 + col] =
        m_whiteBalance[row * 3 + 0] * m_colorTransform[0 * 3 + col] +
        m_whiteBalance[row * 3 + 1] * m_colorTransform[1 * 3 + col] +
        m_whiteBalance[row * 3 + 2] * m_colorTransform[2 * 3 + col];
    }
  }
}

// CUDA kernel to do RGB8 conversion, not rotating the image. Now uses constant memory.
__global__ void BA10ToRGB8KernelNoRotate(int width, int height, uint16_t* inImage, int inStridePixels,
  uint8_t* outImage, int outStrideBytes)
{
  int xh = blockIdx.x * blockDim.x + threadIdx.x;
  int yh = blockIdx.y * blockDim.y + threadIdx.y;
  if (xh < width / 2 && yh < height / 2) {
    BA10_to_RGB8_kernel(xh, yh, width, height, inImage, inStridePixels, outImage, outStrideBytes, d_combinedTransform_RGB8, false);
  }
}

// CUDA kernel to do RGB8 conversion, rotating the image. Now uses constant memory.
__global__ void BA10ToRGB8KernelRotate(int width, int height, uint16_t* inImage, int inStridePixels,
  uint8_t* outImage, int outStrideBytes)
{
  int xh = blockIdx.x * blockDim.x + threadIdx.x;
  int yh = blockIdx.y * blockDim.y + threadIdx.y;
  if (xh < width / 2 && yh < height / 2) {
    BA10_to_RGB8_kernel(xh, yh, width, height, inImage, inStridePixels, outImage, outStrideBytes, d_combinedTransform_RGB8, true);
  }
}

bool BA10_Converter_RGB8::Convert(uint16_t* inImage, std::vector<OutputPlane> outImage)
{
  if (outImage.size() != 1) {
    return false;
  }
  if (!inImage || !outImage[0].data) {
    return false;
  }

  if (m_useCUDA) {
    // Copy the host combined transform into constant memory
    cudaError_t ret = cudaMemcpyToSymbolAsync(d_combinedTransform_RGB8, m_combinedTransform.data(),
      sizeof(float) * 9, 0, cudaMemcpyHostToDevice, m_cudaStream);
    if (ret != cudaSuccess) {
      return false;
    }

    // We only run on half resolution blocks.
    dim3 blockSize(16, 16);
    dim3 gridSize((m_width / 2 + blockSize.x - 1) / blockSize.x, (m_height / 2 + blockSize.y - 1) / blockSize.y);
    if (m_rotate180) {
      BA10ToRGB8KernelRotate << <gridSize, blockSize, 0, m_cudaStream >> > (m_width, m_height, inImage, (m_stride / 2),
        (outImage[0].data), (outImage[0].stride));
    } else {
      BA10ToRGB8KernelNoRotate << <gridSize, blockSize, 0, m_cudaStream >> > (m_width, m_height, inImage, (m_stride / 2),
        (outImage[0].data), (outImage[0].stride));
    }

    // Wait for the kernel to complete and check for errors
    ret = cudaStreamSynchronize(m_cudaStream);
    if (ret != cudaSuccess) {
      return false;
    }
  } else {
    // Call the kernel with different parameters depending on whether we rotate or not to enable compile-time optimization
    // of the rotation case.
    if (m_rotate180) {
      for (int yh = 0; yh < m_height / 2; ++yh) {
        for (int xh = 0; xh < m_width / 2; ++xh) {
          BA10_to_RGB8_kernel(xh, yh, m_width, m_height, inImage, (m_stride / 2), (outImage[0].data), (outImage[0].stride),
            m_combinedTransform.data(), true);
        }
      }
    } else {
      for (int yh = 0; yh < m_height / 2; ++yh) {
        for (int xh = 0; xh < m_width / 2; ++xh) {
          BA10_to_RGB8_kernel(xh, yh, m_width, m_height, inImage, (m_stride / 2), (outImage[0].data), (outImage[0].stride),
            m_combinedTransform.data(), false);
        }
      }
    }
  }

  return true;
}

// CUDA kernel to do BGR8 conversion, not rotating the image. Now uses constant memory.
__global__ void BA10ToBGR8KernelNoRotate(int width, int height, uint16_t* inImage, int inStridePixels,
  uint8_t* outImage, int outStrideBytes)
{
  int xh = blockIdx.x * blockDim.x + threadIdx.x;
  int yh = blockIdx.y * blockDim.y + threadIdx.y;
  if (xh < width / 2 && yh < height / 2) {
    BA10_to_BGR8_kernel(xh, yh, width, height, inImage, inStridePixels, outImage, outStrideBytes, d_combinedTransform_BGR8, false);
  }
}

// CUDA kernel to do BGR8 conversion, rotating the image. Now uses constant memory.
__global__ void BA10ToBGR8KernelRotate(int width, int height, uint16_t* inImage, int inStridePixels,
  uint8_t* outImage, int outStrideBytes)
{
  int xh = blockIdx.x * blockDim.x + threadIdx.x;
  int yh = blockIdx.y * blockDim.y + threadIdx.y;
  if (xh < width / 2 && yh < height / 2) {
    BA10_to_BGR8_kernel(xh, yh, width, height, inImage, inStridePixels, outImage, outStrideBytes, d_combinedTransform_BGR8, true);
  }
}

bool BA10_Converter_BGR8::Convert(uint16_t* inImage, std::vector<OutputPlane> outImage)
{
  if (outImage.size() != 1) {
    return false;
  }
  if (!inImage || !outImage[0].data) {
    return false;
  }

  if (m_useCUDA) {
    // Copy the host combined transform into constant memory
    cudaError_t ret = cudaMemcpyToSymbolAsync(d_combinedTransform_BGR8, m_combinedTransform.data(),
      sizeof(float) * 9, 0, cudaMemcpyHostToDevice, m_cudaStream);
    if (ret != cudaSuccess) {
      return false;
    }

    // We only run on half resolution blocks.
    dim3 blockSize(16, 16);
    dim3 gridSize((m_width / 2 + blockSize.x - 1) / blockSize.x, (m_height / 2 + blockSize.y - 1) / blockSize.y);
    if (m_rotate180) {
      BA10ToBGR8KernelRotate << <gridSize, blockSize, 0, m_cudaStream >> > (m_width, m_height, inImage, (m_stride / 2),
        (outImage[0].data), (outImage[0].stride));
    } else {
      BA10ToBGR8KernelNoRotate << <gridSize, blockSize, 0, m_cudaStream >> > (m_width, m_height, inImage, (m_stride / 2),
        (outImage[0].data), (outImage[0].stride));
    }

    // Wait for the kernel to complete and check for errors
    ret = cudaStreamSynchronize(m_cudaStream);
    if (ret != cudaSuccess) {
      return false;
    }
  } else {
    // Call the kernel with different parameters depending on whether we rotate or not to enable compile-time optimization
    // of the rotation case.
    if (m_rotate180) {
      for (int yh = 0; yh < m_height / 2; ++yh) {
        for (int xh = 0; xh < m_width / 2; ++xh) {
          BA10_to_BGR8_kernel(xh, yh, m_width, m_height, inImage, (m_stride / 2), (outImage[0].data), (outImage[0].stride),
            m_combinedTransform.data(), true);
        }
      }
    } else {
      for (int yh = 0; yh < m_height / 2; ++yh) {
        for (int xh = 0; xh < m_width / 2; ++xh) {
          BA10_to_BGR8_kernel(xh, yh, m_width, m_height, inImage, (m_stride / 2), (outImage[0].data), (outImage[0].stride),
            m_combinedTransform.data(), false);
        }
      }
    }
  }

  return true;
}

// Definition and initialization of the static member declared in the header.
// Required for C++14: non-constexpr static class data must be defined in a single translation unit.
/* These coefficients are for BT.601 standard definition video modified to span the full range.
/* BT.601 maps RGB in [0,1023] to Y in [16,235] and U,V in [16,240].
   Because the representation above scales brightness input by 0.8588,
   we must scale the brightness by 1.1644 to bring it back to unity gain.
   Because the UV counts are 16 shy of the 128 range, we must scale by 128 / (128-16) or 1.142857. */
constexpr float yScale = 1.1644f;
constexpr float uvScale = 1.142857f;
std::array<float, 9> BA10_Converter_NV12::BT601FullScale = {
    0.2568f * yScale, 0.5041f * yScale, 0.0979f * yScale,     // Y coefficients
   -0.1482f * uvScale, -0.2910f * uvScale, 0.4392f * uvScale, // U coefficients
    0.4392f * uvScale, -0.3678f * uvScale, -0.0714f * uvScale // V coefficients
};

std::array<float, 9> BA10_Converter_NV12::MonochromeFullScale = {
    0.2568f * yScale, 0.5041f * yScale, 0.0979f * yScale, // Y coefficients
    0.0f, 0.0f, 0.0f,                                     // U coefficients (set to mid-range)
    0.0f, 0.0f, 0.0f                                      // V coefficients (set to mid-range)
};

BA10_Converter_NV12::BA10_Converter_NV12(uint16_t width, uint16_t height, uint16_t stride, std::array<float, 9> RGB2YUV,
  std::array<float, 9> colorTransform, std::array<float, 9> whiteBalance, bool rotate180)
  : BA10_Converter(width, height, stride, colorTransform, whiteBalance, rotate180)
  , m_RGB2YUV(RGB2YUV)
{
  CombineMatrices();
}

// CUDA kernel to do NV12 conversion, not rotating the image. Now uses constant memory.
__global__ void BA10ToNV12KernelNoRotate(int width, int height, uint16_t* inImage, int inStridePixels,
  uint8_t* yPlane, int yStridePixels, uint8_t* uvPlane, int uvStridePixels)
{
  int xh = blockIdx.x * blockDim.x + threadIdx.x;
  int yh = blockIdx.y * blockDim.y + threadIdx.y;
  if (xh < width / 2 && yh < height / 2) {
    BA10_to_NV12_kernel(xh, yh, width, height, inImage, inStridePixels, yPlane, yStridePixels,
      uvPlane, uvStridePixels, d_combinedTransform_NV12, false);
  }
}

// CUDA kernel to do NV12 conversion, rotating the image. Now uses constant memory.
__global__ void BA10ToNV12KernelRotate(int width, int height, uint16_t* inImage, int inStridePixels,
  uint8_t* yPlane, int yStridePixels, uint8_t* uvPlane, int uvStridePixels)
{
  int xh = blockIdx.x * blockDim.x + threadIdx.x;
  int yh = blockIdx.y * blockDim.y + threadIdx.y;
  if (xh < width / 2 && yh < height / 2) {
    BA10_to_NV12_kernel(xh, yh, width, height, inImage, inStridePixels, yPlane, yStridePixels,
      uvPlane, uvStridePixels, d_combinedTransform_NV12, true);
  }
}

bool BA10_Converter_NV12::Convert(uint16_t* inImage, std::vector<OutputPlane> outImage)
{
  if (outImage.size() != 2) {
    return false;
  }
  if (!inImage || !outImage[0].data || !outImage[1].data) {
    return false;
  }

  uint8_t* outImageY = outImage[0].data;
  uint8_t* outImageUV = outImage[1].data;

  if (m_useCUDA) {
    // Copy the host combined transform into constant memory
    cudaError_t ret = cudaMemcpyToSymbolAsync(d_combinedTransform_NV12, m_combinedTransform.data(),
      sizeof(float) * 9, 0, cudaMemcpyHostToDevice, m_cudaStream);
    if (ret != cudaSuccess) {
      return false;
    }

    // We only run on half resolution blocks.
    // The strides are in pixels for the kernels, so divide the RAW and UV channel strides by 2.
    dim3 blockSize(16, 16);
    dim3 gridSize((m_width/2 + blockSize.x - 1) / blockSize.x, (m_height/2 + blockSize.y - 1) / blockSize.y);
    if (m_rotate180) {
      BA10ToNV12KernelRotate << <gridSize, blockSize, 0, m_cudaStream >> > (m_width, m_height, inImage, (m_stride/2),
        outImageY, outImage[0].stride, outImageUV, (outImage[1].stride / 2));
    } else {
      BA10ToNV12KernelNoRotate << <gridSize, blockSize, 0, m_cudaStream >> > (m_width, m_height, inImage, (m_stride / 2),
        outImageY, outImage[0].stride, outImageUV, (outImage[1].stride / 2));
    }

    // Wait for the kernel to complete and check for errors
    ret = cudaStreamSynchronize(m_cudaStream);
    if (ret != cudaSuccess) {
      return false;
    }
  } else {
    // CPU implementation.
    // Call the kernel with different parameters depending on whether we rotate or not to enable compile-time optimization
    // of the rotation case.
    if (m_rotate180) {
      for (int yh = 0; yh < m_height / 2; ++yh) {
        for (int xh = 0; xh < m_width / 2; ++xh) {
          BA10_to_NV12_kernel(xh, yh, m_width, m_height, inImage, (m_stride / 2), outImageY, outImage[0].stride,
            outImageUV, (outImage[1].stride / 2), m_combinedTransform.data(), true);
        }
      }
    } else {
      for (int yh = 0; yh < m_height / 2; ++yh) {
        for (int xh = 0; xh < m_width / 2; ++xh) {
          BA10_to_NV12_kernel(xh, yh, m_width, m_height, inImage, (m_stride / 2), outImageY, outImage[0].stride,
            outImageUV, (outImage[1].stride / 2), m_combinedTransform.data(), false);
        }
      }
    }
  }

  return true;
}

void BA10_Converter_NV12::CombineMatrices()
{
  // Call the base class method to combine color transform and white balance.
  BA10_Converter::CombineMatrices();

  // Combine the combined matrix with the RGB to YUV conversion matrix.
  std::array<float, 9> oldCombined = m_combinedTransform;
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      m_combinedTransform[row * 3 + col] =
        m_RGB2YUV[row * 3 + 0] * oldCombined[0 * 3 + col] +
        m_RGB2YUV[row * 3 + 1] * oldCombined[1 * 3 + col] +
        m_RGB2YUV[row * 3 + 2] * oldCombined[2 * 3 + col];
    }
  }
}

BA10_Resampler::BA10_Resampler(uint16_t inWidth, uint16_t inHeight, uint16_t inStride,
  uint16_t outWidth, uint16_t outHeight, uint16_t outStride, ResamplingApproach approach)
  : m_inWidth(inWidth), m_inHeight(inHeight), m_inStridePixels(inStride/2)
  , m_outWidth(outWidth), m_outHeight(outHeight), m_outStridePixels(outStride/2)
  , m_approach(approach)
  , m_useCUDA(true), m_cudaStream(nullptr)
{
}

void BA10_Resampler::SetUseCUDA(bool useCUDA, cudaStream_t stream)
{
  m_useCUDA = useCUDA;
  m_cudaStream = stream;
}

/// @brief CUDA kernel to do nearest neighbor sampling.  Run on grid that is half the output pixels in X and Y.
/// Each thread handles a 2x2 block of output pixels, which corresponds to one pixel in the Bayer pattern of the input.
/// @param inImage Input image in BA10 format (16 bits per pixel, Bayer pattern).
/// @param inXScale Scale factor to apply to X coordinates when mapping from output to input space.
///        This should map the whole input width to the whole output width.
/// @param inYScale Scale factor to apply to Y coordinates when mapping from output to input space.
///        This should map the whole input height to the whole output height.
/// @param inStridePixels Stride of the input image in pixels (not bytes).
/// @param outImage Output image buffer to write the resampled image into.
///        This should be in the same BA10 format as the input (16 bits per pixel, Bayer pattern).
/// @param outHalfWidth Half the width of the output image in pixels (not bytes).
/// @param outHalfHeight Half the height of the output image in pixels (not bytes).
/// @param outStridePixels Stride of the output image in pixels (not bytes).
__global__ void BA10ResampleNearestKernel(uint16_t const* inImage, float inXScale, float inYScale, int inStridePixels,
  uint16_t* outImage, int outHalfWidth, int outHalfHeight, int outStridePixels)
{
  int xh = blockIdx.x * blockDim.x + threadIdx.x;
  int yh = blockIdx.y * blockDim.y + threadIdx.y;
  if (xh < outHalfWidth && yh < outHalfHeight) {
    int inX = (2*xh * inXScale + 0.4999f);   ///< Round to nearest integer by adding 0.4999 before truncating to int.
    inX -= (inX % 2); // Ensure we are on the correct pixel in the Bayer pattern by rounding down to nearest even number.
    int inY = (2*yh * inYScale + 0.4999f);   ///< Round to nearest integer by adding 0.4999 before truncating to int.
    inY -= (inY % 2); // Ensure we are on the correct pixel in the Bayer pattern by rounding down to nearest even number.

    // Handle the block of 2x2 pixels in the Bayer pattern.
    outImage[(2*yh  ) * outStridePixels + (2*xh  )] = inImage[(inY  ) * inStridePixels + (inX  )];
    outImage[(2*yh  ) * outStridePixels + (2*xh+1)] = inImage[(inY  ) * inStridePixels + (inX+1)];
    outImage[(2*yh+1) * outStridePixels + (2*xh  )] = inImage[(inY+1) * inStridePixels + (inX  )];
    outImage[(2*yh+1) * outStridePixels + (2*xh+1)] = inImage[(inY+1) * inStridePixels + (inX+1)];
  }
}

bool BA10_Resampler::Resample(uint16_t* inImage, uint16_t* outImage)
{
  if (!inImage || !outImage) {
    return false;
  }
  if (m_inWidth % 2 != 0 || m_inHeight % 2 != 0 || m_outWidth % 2 != 0 || m_outHeight % 2 != 0) {
    return false; // For simplicity, we require even dimensions since BA10 is in a Bayer format.
  }

  // For simplicity, we only implement nearest neighbor resampling here. More complex approaches could be added later.
  if (m_approach == ResamplingApproach::NEAREST) {
    float xScale = (m_inWidth - 1.0f) / (m_outWidth - 1.0f);
    float yScale = (m_inHeight - 1.0f) / (m_outHeight - 1.0f);
    int outHalfWidth = m_outWidth / 2;
    int outHalfHeight = m_outHeight / 2;
    if (m_useCUDA) {
      dim3 blockSize(16, 16);
      dim3 gridSize((outHalfWidth + blockSize.x - 1) / blockSize.x, (outHalfHeight + blockSize.y - 1) / blockSize.y);
      BA10ResampleNearestKernel << <gridSize, blockSize, 0, m_cudaStream >> > (inImage, xScale, yScale, m_inStridePixels,
        outImage, outHalfWidth, outHalfHeight, m_outStridePixels);
      if (cudaSuccess != cudaStreamSynchronize(m_cudaStream)) {
        return false;
      }
    } else {
      for (int yh = 0; yh < outHalfHeight; ++yh) {
        for (int xh = 0; xh < outHalfWidth; ++xh) {
          int inX = static_cast<int>(2 * xh * xScale + 0.4999f);   ///< Round to nearest integer by adding 0.4999 before truncating to int.
          inX -= (inX % 2); // Ensure we are on the correct pixel in the Bayer pattern by rounding down to nearest even number.
          int inY = static_cast<int>(2 * yh * yScale + 0.4999f);   ///< Round to nearest integer by adding 0.4999 before truncating to int.
          inY -= (inY % 2); // Ensure we are on the correct pixel in the Bayer pattern by rounding down to nearest even number.
          // Handle the block of 2x2 pixels in the Bayer pattern.
          outImage[(2 * yh    ) * m_outStridePixels + (2 * xh    )] = inImage[(inY    ) * m_inStridePixels + (inX    )];
          outImage[(2 * yh    ) * m_outStridePixels + (2 * xh + 1)] = inImage[(inY    ) * m_inStridePixels + (inX + 1)];
          outImage[(2 * yh + 1) * m_outStridePixels + (2 * xh    )] = inImage[(inY + 1) * m_inStridePixels + (inX    )];
          outImage[(2 * yh + 1) * m_outStridePixels + (2 * xh + 1)] = inImage[(inY + 1) * m_inStridePixels + (inX + 1)];
        }
      }
    }

    return true;
  }

  return false; // Unsupported resampling approach
}

std::string BA10_Converter_Test()
{
    // Allocate and fill an input buffer.  Use a stride that is wider than the width.
    int width = 640;
    int height = 480;
    int stridePixels = 1024; // Stride in pixels (not bytes)
    // Allocate the input buffer using CUDA managed memory so both CPU and CUDA can access it in different parts of the test.
    uint16_t* inFrame = nullptr;
    size_t inFrameCount = stridePixels * height;
    if (cudaMallocManaged(&inFrame, inFrameCount * 2) != cudaSuccess) {
        return "Failed to allocate managed memory for input frame";
    }
    // Fill upper-left corner with red (upper right Bayer block set).
    for (int y = 0; y < height/2; y += 2) {
        for (int x = 1; x < width/2; x += 2) {
            inFrame[y * stridePixels + x] = 1023 << 6;
        }
    }
    // Fill upper-right corner with blue (lower left Bayer block set).
    for (int y = 1; y < height/2; y += 2) {
        for (int x = width/2; x < width; x += 2) {
            inFrame[y * stridePixels + x] = 1023 << 6;
        }
    }
    // Fill lower left corner with half-brightness green (upper left and lower right Bayer blocks set).
    for (int y = height/2; y < height; y += 2) {
        for (int x = 0; x < width/2; x += 2) {
            inFrame[y * stridePixels + x] = 512 << 6;
            inFrame[(y+1) * stridePixels + (x+1)] = 512 << 6;
        }
    }
    // Fill in lower-right corner with bright white to verify clamping.
    for (int y = height/2; y < height; y++) {
        for (int x = width/2; x < width; x++) {
            inFrame[y * stridePixels + x] = 1023 << 6;
        }
    }
    // Fill in 1's in the lower-order bits to verify that they are being ignored during conversion.
    // The camera driver sometimes sets some of them to nonzero, so we need to ensure that the conversion
    // ignores them.
    for (int i = 0; i < inFrameCount; ++i) {
        inFrame[i] |= 0x003f; // Set the six lowest bits to 1
    }

    // Test both CPU and CUDA conversions.
    for (int useCUDA = 0; useCUDA <= 1; ++useCUDA) {
      std::string cudaState = (useCUDA != 0) ? " using CUDA" : " using CPU";
      {
        // Allocate and zero an output buffer for the RGB8 test.
        uint8_t* outFrame = nullptr;
        size_t outFrameCount = stridePixels * height * 3;
        if (cudaMallocManaged(&outFrame, outFrameCount) != cudaSuccess) {
            return "Failed to allocate managed memory for RGB8 output frame" + cudaState;
        }

        // Convert BA10 to RGB8.
        BA10_Converter_RGB8 converter(width, height, uint16_t(stridePixels * sizeof(uint16_t)));
        converter.SetUseCUDA(useCUDA != 0);
        OutputPlane outPlane = { outFrame, static_cast<uint16_t>(stridePixels * 3) };
        if (!converter.Convert(inFrame, { outPlane })) {
          return "Failed to convert BA10 to RGB8" + cudaState;
        }

        // Verify that we get the expected colors in the centers of the regions.
        int quarterWidth = width / 4;
        int quarterHeight = height / 4;
        int threeQuarterWidth = 3 * quarterWidth;
        int threeQuarterHeight = 3 * quarterHeight;
        std::vector< std::array<int, 2> > locations = {
            {quarterWidth, quarterHeight}, // Upper-left
            {threeQuarterWidth, quarterHeight}, // Upper-right
            {quarterWidth, threeQuarterHeight}, // Lower-left
            {threeQuarterWidth, threeQuarterHeight} // Lower-right
        };
        std::vector< std::array<uint8_t, 3> > expectedColors = {
            {255,   0, 0},   // Upper-left: Red
            {0,     0, 255}, // Upper-right: Blue
            {0,   128, 0},   // Lower-left: Green half brightness
            {255, 255, 255}  // Lower-right: White
        };
        for (size_t i = 0; i < locations.size(); ++i) {
          int x = locations[i][0];
          int y = locations[i][1];
          int index = (y * stridePixels + x) * 3;
          if (outFrame[index + 0] != expectedColors[i][0] || // Red
            outFrame[index + 1] != expectedColors[i][1] || // Green
            outFrame[index + 2] != expectedColors[i][2]) { // Blue
            return "RGB8 test failed: color mismatch at (" + std::to_string(x) + ", " + std::to_string(y) + "): got "
              + std::to_string((int)outFrame[index + 0]) + "," + std::to_string((int)outFrame[index + 1]) + ","
              + std::to_string((int)outFrame[index + 2]) + "; expected " + std::to_string((int)expectedColors[i][0])
              + "," + std::to_string((int)expectedColors[i][1]) + "," + std::to_string((int)expectedColors[i][2]);
          }
        }
        cudaFree(outFrame);
      }

      {
        // Allocate and zero an output buffer for the rotated RGB8 test.
        uint8_t* outFrame = nullptr;
        size_t outFrameCount = stridePixels * height * 3;
        if (cudaMallocManaged(&outFrame, outFrameCount) != cudaSuccess) {
          return "Failed to allocate managed memory for rotated RGB8 output frame" + cudaState;
        }

        // Convert BA10 to RGB8.
        BA10_Converter_RGB8 converter(width, height, uint16_t(stridePixels * sizeof(uint16_t)),
          BA10_Converter::IdentityTransform, BA10_Converter::IdentityTransform, true);
        converter.SetUseCUDA(useCUDA != 0);
        OutputPlane outPlane = { outFrame, static_cast<uint16_t>(stridePixels * 3) };
        if (!converter.Convert(inFrame, { outPlane })) {
          return "Failed to convert BA10 to rotated RGB8" + cudaState;
        }

        // Verify that we get the expected colors in the centers of the regions.
        int quarterWidth = width / 4;
        int quarterHeight = height / 4;
        int threeQuarterWidth = 3 * quarterWidth;
        int threeQuarterHeight = 3 * quarterHeight;
        std::vector< std::array<int, 2> > locations = {
            {quarterWidth, quarterHeight}, // Upper-left
            {threeQuarterWidth, quarterHeight}, // Upper-right
            {quarterWidth, threeQuarterHeight}, // Lower-left
            {threeQuarterWidth, threeQuarterHeight} // Lower-right
        };
        std::vector< std::array<uint8_t, 3> > expectedColors = {
            {255,   0, 0},   // Upper-left: Red
            {0,     0, 255}, // Upper-right: Blue
            {0,   128, 0},   // Lower-left: Green half brightness
            {255, 255, 255}  // Lower-right: White
        };
        for (size_t i = 0; i < locations.size(); ++i) {
          int x = (width - 1) - locations[i][0];
          int y = (height - 1) - locations[i][1];
          int index = (y * stridePixels + x) * 3;
          if (outFrame[index + 0] != expectedColors[i][0] || // Red
              outFrame[index + 1] != expectedColors[i][1] || // Green
              outFrame[index + 2] != expectedColors[i][2]) { // Blue
            return "Rotated RGB8 test failed: color mismatch at (" + std::to_string(x) + ", " + std::to_string(y) + "): got "
              + std::to_string((int)outFrame[index + 0]) + "," + std::to_string((int)outFrame[index + 1]) + ","
              + std::to_string((int)outFrame[index + 2]) + "; expected " + std::to_string((int)expectedColors[i][0])
              + "," + std::to_string((int)expectedColors[i][1]) + "," + std::to_string((int)expectedColors[i][2]);
          }
        }
        cudaFree(outFrame);
      }

      {
        // Allocate and zero an output buffer for the BGR8 test.
        uint8_t* outFrame = nullptr;
        size_t outFrameCount = stridePixels * height * 3;
        if (cudaMallocManaged(&outFrame, outFrameCount) != cudaSuccess) {
          return "Failed to allocate managed memory for BGR8 output frame" + cudaState;
        }

        // Convert BA10 to BGR8.
        BA10_Converter_BGR8 converter(width, height, uint16_t(stridePixels * sizeof(uint16_t)));
        converter.SetUseCUDA(useCUDA != 0);
        OutputPlane outPlane = { outFrame, static_cast<uint16_t>(stridePixels * 3) };
        if (!converter.Convert(inFrame, { outPlane })) {
          return "Failed to convert BA10 to BGR8" + cudaState;
        }

        // Verify that we get the expected colors in the centers of the regions.
        int quarterWidth = width / 4;
        int quarterHeight = height / 4;
        int threeQuarterWidth = 3 * quarterWidth;
        int threeQuarterHeight = 3 * quarterHeight;
        std::vector< std::array<int, 2> > locations = {
            {quarterWidth, quarterHeight}, // Upper-left
            {threeQuarterWidth, quarterHeight}, // Upper-right
            {quarterWidth, threeQuarterHeight}, // Lower-left
            {threeQuarterWidth, threeQuarterHeight} // Lower-right
        };
        std::vector< std::array<uint8_t, 3> > expectedColors = {
            {255,   0, 0},   // Upper-left: Red
            {0,     0, 255}, // Upper-right: Blue
            {0,   128, 0},   // Lower-left: Green half brightness
            {255, 255, 255}  // Lower-right: White
        };
        for (size_t i = 0; i < locations.size(); ++i) {
          int x = locations[i][0];
          int y = locations[i][1];
          int index = (y * stridePixels + x) * 3;
          if (outFrame[index + 0] != expectedColors[i][2] || // Red
              outFrame[index + 1] != expectedColors[i][1] || // Green
              outFrame[index + 2] != expectedColors[i][0]) { // Blue
            return "BGR8 test failed: color mismatch at (" + std::to_string(x) + ", " + std::to_string(y) + "): got "
              + std::to_string((int)outFrame[index + 0]) + "," + std::to_string((int)outFrame[index + 1]) + ","
              + std::to_string((int)outFrame[index + 2]) + "; expected " + std::to_string((int)expectedColors[i][2])
              + "," + std::to_string((int)expectedColors[i][1]) + "," + std::to_string((int)expectedColors[i][0]);
          }
        }
        cudaFree(outFrame);
      }

      {
        // Allocate and zero an output buffer for the rotated BGR8 test.
        uint8_t* outFrame = nullptr;
        size_t outFrameCount = stridePixels * height * 3;
        if (cudaMallocManaged(&outFrame, outFrameCount) != cudaSuccess) {
          return "Failed to allocate managed memory for rotated BGR8 output frame" + cudaState;
        }

        // Convert BA10 to BGR8.
        BA10_Converter_BGR8 converter(width, height, uint16_t(stridePixels * sizeof(uint16_t)),
          BA10_Converter::IdentityTransform, BA10_Converter::IdentityTransform, true);
        converter.SetUseCUDA(useCUDA != 0);
        OutputPlane outPlane = { outFrame, static_cast<uint16_t>(stridePixels * 3) };
        if (!converter.Convert(inFrame, { outPlane })) {
          return "Failed to convert BA10 to rotated BGR8" + cudaState;
        }

        // Verify that we get the expected colors in the centers of the regions.
        int quarterWidth = width / 4;
        int quarterHeight = height / 4;
        int threeQuarterWidth = 3 * quarterWidth;
        int threeQuarterHeight = 3 * quarterHeight;
        std::vector< std::array<int, 2> > locations = {
            {quarterWidth, quarterHeight}, // Upper-left
            {threeQuarterWidth, quarterHeight}, // Upper-right
            {quarterWidth, threeQuarterHeight}, // Lower-left
            {threeQuarterWidth, threeQuarterHeight} // Lower-right
        };
        std::vector< std::array<uint8_t, 3> > expectedColors = {
            {255,   0, 0},   // Upper-left: Red
            {0,     0, 255}, // Upper-right: Blue
            {0,   128, 0},   // Lower-left: Green half brightness
            {255, 255, 255}  // Lower-right: White
        };
        for (size_t i = 0; i < locations.size(); ++i) {
          int x = (width - 1) - locations[i][0];
          int y = (height - 1) - locations[i][1];
          int index = (y * stridePixels + x) * 3;
          if (outFrame[index + 0] != expectedColors[i][2] || // Red
              outFrame[index + 1] != expectedColors[i][1] || // Green
              outFrame[index + 2] != expectedColors[i][0]) { // Blue
            return "Rotated BGR8 test failed: color mismatch at (" + std::to_string(x) + ", " + std::to_string(y) + "): got "
              + std::to_string((int)outFrame[index + 0]) + "," + std::to_string((int)outFrame[index + 1]) + ","
              + std::to_string((int)outFrame[index + 2]) + "; expected " + std::to_string((int)expectedColors[i][2])
              + "," + std::to_string((int)expectedColors[i][1]) + "," + std::to_string((int)expectedColors[i][0]);
          }
        }
        cudaFree(outFrame);
      }

      {
        // Allocate and zero an output buffer for the NV12 test.
        uint8_t* outFrame = nullptr;
        size_t outFrameCount = stridePixels * height * 3 / 2;
        if (cudaMallocManaged(&outFrame, outFrameCount) != cudaSuccess) {
            return "Failed to allocate managed memory for NV12 output frame" + cudaState;
        }

        // Convert BA10 to NV12.
        BA10_Converter_NV12 converter(width, height, uint16_t(stridePixels * sizeof(uint16_t)));
        converter.SetUseCUDA(useCUDA != 0);
        OutputPlane outPlaneY = { outFrame, static_cast<uint16_t>(stridePixels) };
        OutputPlane outPlaneUV = { outFrame + stridePixels * height, static_cast<uint16_t>(stridePixels * 2 / 2) };
        if (!converter.Convert(inFrame, { outPlaneY, outPlaneUV })) {
          return "Failed to convert BA10 to NV12" + cudaState;
        }

        // Verify that we get the expected colors in the centers of the regions.
        int quarterWidth = width / 4;
        int quarterHeight = height / 4;
        int threeQuarterWidth = 3 * quarterWidth;
        int threeQuarterHeight = 3 * quarterHeight;
        std::vector< std::array<int, 2> > locations = {
            {quarterWidth, quarterHeight}, // Upper-left
            {threeQuarterWidth, quarterHeight}, // Upper-right
            {quarterWidth, threeQuarterHeight}, // Lower-left
            {threeQuarterWidth, threeQuarterHeight} // Lower-right
        };
        std::vector< std::array<uint8_t, 3> > expectedColors = {
            {76, 85, 255},  // Upper-left: Red
            {29, 255, 107}, // Upper-right: Blue
            {75, 85, 74},   // Lower-left: Green half brightness
            {255, 128, 128} // Lower-right: White
        };
        for (size_t i = 0; i < locations.size(); ++i) {
          int x = locations[i][0];
          int y = locations[i][1];

          // Check the Y channel for luminance
          int index = y * stridePixels + x;
          if (outFrame[index] != expectedColors[i][0]) { // Y channel
            return "NV12 test failed: Y channel mismatch at (" + std::to_string(x) + ", " + std::to_string(y)
              + "): got " + std::to_string((int)outFrame[index]) + "; expected " + std::to_string((int)expectedColors[i][0]) + cudaState;
          }

          // Check the UV channels for chrominance
          index = stridePixels * height + (y / 2) * (stridePixels)+(x / 2) * 2; // UV index
          if (outFrame[index + 0] != expectedColors[i][1] || // U channel
            outFrame[index + 1] != expectedColors[i][2]) { // V channel
            return "NV12 test failed: UV channel mismatch at (" + std::to_string(x) + ", " + std::to_string(y)
              + "): got " + std::to_string((int)outFrame[index + 0]) + "," + std::to_string((int)outFrame[index + 1])
              + "; expected " + std::to_string((int)expectedColors[i][1]) + "," + std::to_string((int)expectedColors[i][2]) + cudaState;
          }
        }
        cudaFree(outFrame);
      }

      {
        // Allocate and zero an output buffer for the rotated NV12 test.
        uint8_t* outFrame = nullptr;
        size_t outFrameCount = stridePixels * height * 3 / 2;
        if (cudaMallocManaged(&outFrame, outFrameCount) != cudaSuccess) {
          return "Failed to allocate managed memory for rotated NV12 output frame" + cudaState;
        }

        // Convert BA10 to NV12.
        BA10_Converter_NV12 converter(width, height, uint16_t(stridePixels * sizeof(uint16_t)),
          BA10_Converter_NV12::BT601FullScale, BA10_Converter::IdentityTransform, BA10_Converter::IdentityTransform, true);
        converter.SetUseCUDA(useCUDA != 0);
        OutputPlane outPlaneY = { outFrame, static_cast<uint16_t>(stridePixels) };
        OutputPlane outPlaneUV = { outFrame + stridePixels * height, static_cast<uint16_t>(stridePixels * 2 / 2) };
        if (!converter.Convert(inFrame, { outPlaneY, outPlaneUV })) {
          return "Failed to convert BA10 to rotated NV12" + cudaState;
        }

        // Verify that we get the expected colors in the centers of the regions.
        int quarterWidth = width / 4;
        int quarterHeight = height / 4;
        int threeQuarterWidth = 3 * quarterWidth;
        int threeQuarterHeight = 3 * quarterHeight;
        std::vector< std::array<int, 2> > locations = {
            {quarterWidth, quarterHeight}, // Upper-left
            {threeQuarterWidth, quarterHeight}, // Upper-right
            {quarterWidth, threeQuarterHeight}, // Lower-left
            {threeQuarterWidth, threeQuarterHeight} // Lower-right
        };
        std::vector< std::array<uint8_t, 3> > expectedColors = {
            {76, 85, 255},  // Upper-left: Red
            {29, 255, 107}, // Upper-right: Blue
            {75, 85, 74},   // Lower-left: Green half brightness
            {255, 128, 128} // Lower-right: White
        };
        for (size_t i = 0; i < locations.size(); ++i) {
          int x = (width - 1) - locations[i][0];
          int y = (height - 1) - locations[i][1];

          // Check the Y channel for luminance
          int index = y * stridePixels + x;
          if (outFrame[index] != expectedColors[i][0]) { // Y channel
            return "Rotated NV12 test failed: Y channel mismatch at (" + std::to_string(x) + ", " + std::to_string(y)
              + "): got " + std::to_string((int)outFrame[index]) + "; expected " + std::to_string((int)expectedColors[i][0]) + cudaState;
          }

          // Check the UV channels for chrominance
          index = stridePixels * height + (y / 2) * (stridePixels)+(x / 2) * 2; // UV index
          if (outFrame[index + 0] != expectedColors[i][1] || // U channel
            outFrame[index + 1] != expectedColors[i][2]) { // V channel
            return "Rotated NV12 test failed: UV channel mismatch at (" + std::to_string(x) + ", " + std::to_string(y)
              + "): got " + std::to_string((int)outFrame[index + 0]) + "," + std::to_string((int)outFrame[index + 1])
              + "; expected " + std::to_string((int)expectedColors[i][1]) + "," + std::to_string((int)expectedColors[i][2]) + cudaState;
          }
        }
        cudaFree(outFrame);
      }

      {
        // Use a color transformation matrix that sends the green value to all three channels.
        std::array<float, 9> greenTransform = {
            0.0f, 1.0f, 0.0f,
            0.0f, 1.0f, 0.0f,
            0.0f, 1.0f, 0.0f
        };

        // Allocate and zero an output buffer for the RGB8 test.
        uint8_t* outFrame = nullptr;
        size_t outFrameCount = stridePixels * height * 3;
        if (cudaMallocManaged(&outFrame, outFrameCount) != cudaSuccess) {
          return "Failed to allocate managed memory for RGB8 output frame" + cudaState;
        }

        // Convert BA10 to RGB8 with the green transform.
        BA10_Converter_RGB8 converter(width, height, uint16_t(stridePixels * sizeof(uint16_t)), greenTransform);
        converter.SetUseCUDA(useCUDA != 0);
        OutputPlane outPlane = { outFrame, static_cast<uint16_t>(stridePixels * 3) };
        if (!converter.Convert(inFrame, { outPlane })) {
          return "Failed to convert BA10 to RGB8 with green transform" + cudaState;
        }

        // Verify that we get the expected colors in the centers of the regions.
        int quarterWidth = width / 4;
        int quarterHeight = height / 4;
        int threeQuarterWidth = 3 * quarterWidth;
        int threeQuarterHeight = 3 * quarterHeight;
        std::vector< std::array<int, 2> > locations = {
            {quarterWidth, quarterHeight}, // Upper-left
            {threeQuarterWidth, quarterHeight}, // Upper-right
            {quarterWidth, threeQuarterHeight}, // Lower-left
            {threeQuarterWidth, threeQuarterHeight} // Lower-right
        };
        std::vector< std::array<uint8_t, 3> > expectedColors = {
            {0, 0, 0},     // Upper-left: Red becomes black
            {0, 0, 0},     // Upper-right: Blue becomes black
            {128, 128, 128}, // Lower-left: Green half brightness becomes gray half brightness
            {255, 255, 255}  // Lower-right: White remains white
        };
        for (size_t i = 0; i < locations.size(); ++i) {
          int x = locations[i][0];
          int y = locations[i][1];
          int index = (y * stridePixels + x) * 3;
          if (outFrame[index + 0] != expectedColors[i][0] || // Red
            outFrame[index + 1] != expectedColors[i][1] || // Green
            outFrame[index + 2] != expectedColors[i][2]) { // Blue
            return "RGB8 green transform test failed: color mismatch at (" + std::to_string(x) + ", " + std::to_string(y) + "): got "
              + std::to_string((int)outFrame[index + 0]) + "," + std::to_string((int)outFrame[index + 1]) + ","
              + std::to_string((int)outFrame[index + 2]) + "; expected " + std::to_string((int)expectedColors[i][0])
              + "," + std::to_string((int)expectedColors[i][1]) + "," + std::to_string((int)expectedColors[i][2]) + cudaState;
          }
        }
        cudaFree(outFrame);
      }

      {
        // Test an NV12 conversion with a white balance that copies red to all channels.
        std::array<float, 9> redWhiteBalance = {
            1.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f
        };

        // Allocate and zero an output buffer for the NV12 test.
        uint8_t* outFrame = nullptr;
        size_t outFrameCount = stridePixels * height * 3 / 2;
        if (cudaMallocManaged(&outFrame, outFrameCount) != cudaSuccess) {
            return "Failed to allocate managed memory for NV12 output frame with red white balance" + cudaState;
        }
        // Convert BA10 to NV12 with the red white balance.
        BA10_Converter_NV12 converter(width, height, uint16_t(stridePixels * sizeof(uint16_t)), BA10_Converter_NV12::BT601FullScale,
          BA10_Converter::IdentityTransform, redWhiteBalance);
        converter.SetUseCUDA(useCUDA != 0);
        OutputPlane outPlaneY = { outFrame, static_cast<uint16_t>(stridePixels) };
        OutputPlane outPlaneUV = { outFrame + stridePixels * height, static_cast<uint16_t>(stridePixels * 2 / 2) };
        if (!converter.Convert(inFrame, { outPlaneY, outPlaneUV })) {
          return "Failed to convert BA10 to NV12 with red white balance" + cudaState;
        }

        // Verify that we get the expected colors in the centers of the regions.
        int quarterWidth = width / 4;
        int quarterHeight = height / 4;
        int threeQuarterWidth = 3 * quarterWidth;
        int threeQuarterHeight = 3 * quarterHeight;
        std::vector< std::array<int, 2> > locations = {
            {quarterWidth, quarterHeight}, // Upper-left
            {threeQuarterWidth, quarterHeight}, // Upper-right
            {quarterWidth, threeQuarterHeight}, // Lower-left
            {threeQuarterWidth, threeQuarterHeight} // Lower-right
        };
        std::vector< std::array<uint8_t, 3> > expectedColors = {
            {255, 128, 128},  // Upper-left: Red becomes white
            {0, 128, 128},  // Upper-right: Red becomes black
            {0, 128, 128},  // Lower-left: Green becomes black 
            {255, 128, 128} // Lower-right: White
        };
        for (size_t i = 0; i < locations.size(); ++i) {
          int x = locations[i][0];
          int y = locations[i][1];
          // Check the Y channel for luminance
          int index = y * stridePixels + x;
          if (outFrame[index] != expectedColors[i][0]) { // Y channel
            return "NV12 red white balance test failed: Y channel mismatch at (" + std::to_string(x) + ", " + std::to_string(y)
              + "): got " + std::to_string((int)outFrame[index]) + "; expected " + std::to_string((int)expectedColors[i][0]) + cudaState;
          }
          // Check the UV channels for chrominance
          index = stridePixels * height + (y / 2) * (stridePixels)+(x / 2) * 2; // UV index
          if (outFrame[index + 0] != expectedColors[i][1] || // U channel
            outFrame[index + 1] != expectedColors[i][2]) { // V channel
            return "NV12 red white balance test failed: UV channel mismatch at (" + std::to_string(x) + ", " + std::to_string(y)
              + "): got " + std::to_string((int)outFrame[index + 0]) + "," + std::to_string((int)outFrame[index + 1])
              + "; expected " + std::to_string((int)expectedColors[i][1]) + "," + std::to_string((int)expectedColors[i][2]) + cudaState;
          }
        }
        cudaFree(outFrame);
      }

      {
        // Test that an RGB conversion that has super high gain clamps to 255.
        std::array<float, 9> highGainWB = {
            1000.0f, 1000.0f, 1000.0f,
            1000.0f, 1000.0f, 1000.0f,
            1000.0f, 1000.0f, 1000.0f
        };

        // Allocate and zero an output buffer for the RGB8 test.
        uint8_t* outFrame = nullptr;
        size_t outFrameCount = stridePixels * height * 3;
        if (cudaMallocManaged(&outFrame, outFrameCount) != cudaSuccess) {
          return "Failed to allocate managed memory for RGB8 output frame" + cudaState;
        }

        // Convert BA10 to RGB8 with the high-gain white balance.
        BA10_Converter_RGB8 converter(width, height, uint16_t(stridePixels * sizeof(uint16_t)),
          BA10_Converter::IdentityTransform, highGainWB);
        converter.SetUseCUDA(useCUDA != 0);
        OutputPlane outPlane = { outFrame, static_cast<uint16_t>(stridePixels * 3) };
        if (!converter.Convert(inFrame, { outPlane })) {
          return "Failed to convert BA10 to RGB8 with high-gain white balance" + cudaState;
        }

        // Verify that all pixels are clamped to 255.
        for (size_t y = 0; y < height; ++y) {
          for (size_t x = 0; x < width; ++x) {
            size_t index = (y * stridePixels + x) * 3;
            if (outFrame[index + 0] != 255 || // Red
              outFrame[index + 1] != 255 || // Green
              outFrame[index + 2] != 255) { // Blue
              return "RGB8 high-gain white balance test failed: pixel at (" + std::to_string(x) + ", " + std::to_string(y)
                + ") is " + std::to_string((int)outFrame[index + 0]) + "," + std::to_string((int)outFrame[index + 1]) + ","
                + std::to_string((int)outFrame[index + 2]) + " instead of 255,255,255" + cudaState;
            }
          }
        }
        cudaFree(outFrame);
      }

      {
        // Test that a conversion with high negative gain clamps to 0.
        std::array<float, 9> negativeGainColor = {
            -1000.0f, -1000.0f, -1000.0f,
            -1000.0f, -1000.0f, -1000.0f,
            -1000.0f, -1000.0f, -1000.0f
        };

        // Allocate and zero an output buffer for the RGB8 test.
        uint8_t* outFrame = nullptr;
        size_t outFrameCount = stridePixels * height * 3;
        if (cudaMallocManaged(&outFrame, outFrameCount) != cudaSuccess) {
          return "Failed to allocate managed memory for RGB8 output frame" + cudaState;
        }

        // Convert BA10 to RGB8 with the negative-gain color mapping.
        BA10_Converter_RGB8 converter(width, height, uint16_t(stridePixels * sizeof(uint16_t)),
          negativeGainColor, BA10_Converter::IdentityTransform);
        converter.SetUseCUDA(useCUDA != 0);
        OutputPlane outPlane = { outFrame, static_cast<uint16_t>(stridePixels * 3) };
        if (!converter.Convert(inFrame, { outPlane })) {
          return "Failed to convert BA10 to RGB8 with negative-gain color mapping" + cudaState;
        }

        // Verify that all pixels are clamped to 0.
        for (size_t y = 0; y < height; ++y) {
          for (size_t x = 0; x < width; ++x) {
            size_t index = (y * stridePixels + x) * 3;
            if (outFrame[index + 0] != 0 || // Red
              outFrame[index + 1] != 0 || // Green
              outFrame[index + 2] != 0) { // Blue
              return "RGB8 negative-gain color mapping test failed: pixel at (" + std::to_string(x) + ", " + std::to_string(y)
                + ") is " + std::to_string((int)outFrame[index + 0]) + "," + std::to_string((int)outFrame[index + 1]) + ","
                + std::to_string((int)outFrame[index + 2]) + " instead of 0,0,0" + cudaState;
            }
          }
        }
        cudaFree(outFrame);
      }

      {
        // Test that a resampling to a smaller resolution gets the expected results.

        // Allocate and zero an output buffer for the resampling test.
        int outWidth = width / 2;
        int outHeight = height / 2;
        uint16_t* outFrame = nullptr;
        size_t outFrameSize = outWidth * outHeight * sizeof(uint16_t);
        if (cudaMallocManaged(&outFrame, outFrameSize) != cudaSuccess) {
          return "Failed to allocate managed memory for resampling smaller output frame" + cudaState;
        }

        // Resample the BA10frame to a smaller BA10 frame.
        BA10_Resampler resampler(width, height, uint16_t(stridePixels * sizeof(uint16_t)),
          outWidth, outHeight, uint16_t(outWidth * sizeof(uint16_t)), BA10_Resampler::ResamplingApproach::NEAREST);
        resampler.SetUseCUDA(useCUDA != 0);
        if (!resampler.Resample(inFrame, outFrame)) {
          return "Failed to resample BA10 frame to smaller resolution" + cudaState;
        }

        // Verify that all pixel blocks match the blocks from the double-sized locations in the input frame.
        for (size_t yh = 0; yh < outHeight/2; ++yh) {
          for (size_t xh = 0; xh < outWidth/2; ++xh) {
            size_t outIndex = 2*yh * outWidth + 2*xh;
            size_t inIndex = (yh * 4) * stridePixels + (xh * 4);
            if (outFrame[outIndex    ] != inFrame[inIndex    ] ||
                outFrame[outIndex + 1] != inFrame[inIndex + 1] ||
                outFrame[outIndex + outWidth    ] != inFrame[inIndex + stridePixels    ] ||
                outFrame[outIndex + outWidth + 1] != inFrame[inIndex + stridePixels + 1]
              ) {
              return "Resampling smaller test failed: pixel at (" + std::to_string(xh) + ", " + std::to_string(yh)
                + ") is " + std::to_string((int)outFrame[outIndex]) + " instead of " + std::to_string((int)inFrame[inIndex]) + cudaState;
            }
          }
        }
        cudaFree(outFrame);
      }

      {
        // Test that a resampling to a larger resolution gets the expected results.

        // Allocate and zero an output buffer for the resampling test.
        int outWidth = width * 2;
        int outHeight = height * 2;
        uint16_t* outFrame = nullptr;
        size_t outFrameSize = outWidth * outHeight * sizeof(uint16_t);
        if (cudaMallocManaged(&outFrame, outFrameSize) != cudaSuccess) {
          return "Failed to allocate managed memory for resampling larger output frame" + cudaState;
        }

        // Resample the BA10frame to a larger BA10 frame.
        BA10_Resampler resampler(width, height, uint16_t(stridePixels * sizeof(uint16_t)),
          outWidth, outHeight, uint16_t(outWidth * sizeof(uint16_t)), BA10_Resampler::ResamplingApproach::NEAREST);
        resampler.SetUseCUDA(useCUDA != 0);
        if (!resampler.Resample(inFrame, outFrame)) {
          return "Failed to resample BA10 frame to larger resolution" + cudaState;
        }

        // Verify that all pixel blocks match the blocks from the half-sized locations in the input frame.
        for (size_t yh = 0; yh < outHeight / 2; ++yh) {
          for (size_t xh = 0; xh < outWidth / 2; ++xh) {
            size_t outIndex = 2 * yh * outWidth + 2 * xh;
            size_t inIndex = (yh / 2 * 2) * stridePixels + (xh / 2 * 2);
            if (outFrame[outIndex    ] != inFrame[inIndex    ] ||
                outFrame[outIndex + 1] != inFrame[inIndex + 1] ||
                outFrame[outIndex + outWidth    ] != inFrame[inIndex + stridePixels    ] ||
                outFrame[outIndex + outWidth + 1] != inFrame[inIndex + stridePixels + 1]
              ) {
              return "Resampling larger test failed: pixel at (" + std::to_string(xh) + ", " + std::to_string(yh)
                + ") is " + std::to_string((int)outFrame[outIndex]) + " instead of " + std::to_string((int)inFrame[inIndex]) + cudaState;
            }
          }
        }
        cudaFree(outFrame);
      }

    } // End of loop over CPU and CUDA

    cudaFree(inFrame);

    return ""; // No errors
}
