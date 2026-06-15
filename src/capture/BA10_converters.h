// Copyright (c) 2025 Transformative Optics Corporation. All rights reserved.

#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <array>
#include <cuda_runtime.h>

/// @brief Structure that holds information about a single image plane in an output image.
/// @details Some image formats, such as NV12, have multiple planes of data.  Others, such as RGB8,
/// have a single plane.  This structure holds the pointer to the data for a single plane.
struct OutputPlane {
    uint8_t* data;              ///< Pointer to the start of the data for this plane.
    uint16_t stride;            ///< Stride (number of bytes per row) of the image.
};

/// @brief Base class for conversion to any output type. Defines the interface.
/// @details a BA10 image is a single-channel-per-pixel Bayer image with 10 bits stored
/// left-justified in a 16-bit unsigned integer.  The Bayer pattern is GRBG.
class BA10_Converter {
public:
  /// @brief Constructor.
  /// @details By default, this will use CUDA conversion on stream 0 and device pointers should be
  /// passed into the Convert() function.  To use CPU conversion, or to use a different CUDA stream,
  /// call SetUseCUDA() after construction.
  /// @param width Width of each input image in single pixels (one Bayer channel per pixel).
  /// @param height Height of each input image in single pixels (one Bayer channel per pixel).
  /// @param stride Stride (number of bytes per row, twice the number of pixels) of each input image.
  /// @param colorTransform 3x3 color transformation matrix stored in a 1D array with 9 elements.
  ///        This is applied before white balance.
  /// @param whiteBalance 3x3 white balance adjustment matrix stored in a 1D array with 9 elements.
  ///        When only applying red, green, and blue multipliers, this is a diagonal matrix with
  ///        values for red, green, and blue multipliers on the diagonal and zeros elsewhere.
  /// @param rotate180 Whether to rotate the image 180 degrees during conversion.
  BA10_Converter(uint16_t width, uint16_t height, uint16_t stride,
    std::array<float, 9> colorTransform, std::array<float, 9> whiteBalance,
    bool rotate180);

  /// @brief Set whether to use CUDA for conversion or not and which CUDA stream to use if so.
  /// @param useCUDA True to use CUDA for conversion, false to use CPU.
  /// @param stream CUDA stream to use for conversion if useCUDA is true.
  virtual void SetUseCUDA(bool useCUDA, cudaStream_t stream = nullptr);

  /// @brief Convert a 16-bits-per-pixel BA10-format input image into the appropriate 8-bits-per-color output image.
  /// @param inImage CPU Pointer to the first pixel in the image to read from.
  /// @param outImage Vector of OutputPlane structures that hold pointers to the output image planes.
  ///        Some formats (like RGB) have a single plane with 3 bytes per pixel, while others (like NV12)
  ///        have multiple planes.  The caller is responsible for allocating sufficient memory for each plane.
  /// @return True if the conversion was successful, false otherwise.
  virtual bool Convert(uint16_t* inImage, std::vector<OutputPlane> outImage) = 0;

  /// @brief Set the color transformation matrix.
  /// @param colorTransform 3x3 color transformation matrix stored in a 1D array with 9 elements.
  virtual void SetColorTransform(std::array<float, 9> colorTransform) {
    m_colorTransform = colorTransform;
    CombineMatrices();  // May be overridden in derived classes.
  }

  /// @brief Set the white balance adjustment matrix.
  /// @param whiteBalance 3x3 white balance adjustment matrix stored in a 1D array with 9 elements. When only
  ///        applying red, green, and blue multipliers, this is a diagonal matrix with those values on the diagonal.
  virtual void SetWhiteBalance(std::array<float, 9> whiteBalance) {
    m_whiteBalance = whiteBalance;
    CombineMatrices();  // May be overridden in derived classes.
  }

  /// @brief Identity matrix constant available for use as a default in color and white balance matrices.
  static std::array<float, 9> IdentityTransform;

  /// @brief Virtual destructor to enable pointers to derived classes to be deleted properly.
  virtual ~BA10_Converter();

protected:
  uint16_t m_width;   ///< Width of the image in single pixels (one Bayer channel per pixel).
  uint16_t m_height;  ///< Height of the image in single pixels (one Bayer channel per pixel).
  uint16_t m_stride;  ///< Stride (number of bytes per row) of the image.
  std::array<float, 9> m_colorTransform;;     ///< Color transformation matrix (applied before white balance).
  std::array<float, 9> m_whiteBalance;        ///< White balance adjustment matrix (applied after color transform).
  bool m_rotate180;  ///< Whether to rotate the image 180 degrees during conversion.

  std::array<float, 9> m_combinedTransform;   ///< Combined color transform and white balance matrix.
  float* m_d_combinedTransform;               ///< Device copy of the combined color transform for use to pass to CUDA kernel.

  bool m_useCUDA;               ///< True to use CUDA for conversion, false to use CPU.
  cudaStream_t m_cudaStream;    ///< CUDA stream to use for conversion if m_useCUDA is true.

  /// @brief Combine the color transform and white balance matrices into a single matrix.
  /// @details This is called whenever either matrix is changed. Derived classes may override when they
  ///          need to combine additional matrices.
  virtual void CombineMatrices();
};

/// @brief Converter for RGB output images.
class BA10_Converter_RGB8 : public BA10_Converter {
public:
  /// @brief Constructor.
  /// @param width Width of the image in single pixels (one Bayer channel per pixel).
  /// @param height Height of the image in single pixels (one Bayer channel per pixel).
  /// @param stride Stride (number of bytes per row) of the image.
  /// @param colorTransform 3x3 color transformation matrix stored in a 1D array with 9 elements.
  /// @param whiteBalance 3x3 white balance adjustment matrix stored in a 1D array with 9 elements.
  /// @param rotate180 Whether to rotate the image 180 degrees during conversion.
  BA10_Converter_RGB8(uint16_t width, uint16_t height, uint16_t stride,
    std::array<float, 9> colorTransform = IdentityTransform, std::array<float, 9> whiteBalance = IdentityTransform,
    bool rotate180 = false)
    : BA10_Converter(width, height, stride, colorTransform, whiteBalance, rotate180) {}

  bool Convert(uint16_t* inImage, std::vector<OutputPlane> outImage) override;
};

/// @brief Converter for BGR output images.
class BA10_Converter_BGR8 : public BA10_Converter {
public:
  /// @brief Constructor.
  /// @param width Width of the image in single pixels (one Bayer channel per pixel).
  /// @param height Height of the image in single pixels (one Bayer channel per pixel).
  /// @param stride Stride (number of bytes per row) of the image.
  /// @param colorTransform 3x3 color transformation matrix stored in a 1D array with 9 elements.
  /// @param whiteBalance 3x3 white balance adjustment matrix stored in a 1D array with 9 elements.
  /// @param rotate180 Whether to rotate the image 180 degrees during conversion.
  BA10_Converter_BGR8(uint16_t width, uint16_t height, uint16_t stride,
    std::array<float, 9> colorTransform = IdentityTransform, std::array<float, 9> whiteBalance = IdentityTransform,
    bool rotate180 = false)
    : BA10_Converter(width, height, stride, colorTransform, whiteBalance, rotate180) {
  }

  bool Convert(uint16_t* inImage, std::vector<OutputPlane> outImage) override;
};

/// @brief Converter for NV12 output images.
class BA10_Converter_NV12 : public BA10_Converter {
public:
  /// @brief Constructor.
  /// @param width Width of the image in single pixels (one Bayer channel per pixel).
  /// @param height Height of the image in single pixels (one Bayer channel per pixel).
  /// @param stride Stride (number of bytes per row) of the image.
  /// @param RGB2YUV Conversion coefficients for RGB to YUV conversion. The first three values are for Y,
  /// the next three for U, and the last three for V. Within each 3-value group, the order is R, G, B.
  /// @param colorTransform 3x3 color transformation matrix stored in a 1D array with 9 elements.
  /// @param whiteBalance 3x3 white balance adjustment matrix stored in a 1D array with 9 elements.
  /// @param rotate180 Whether to rotate the image 180 degrees during conversion.
  BA10_Converter_NV12(uint16_t width, uint16_t height, uint16_t stride, std::array<float, 9> RGB2YUV = BT601FullScale,
    std::array<float, 9> colorTransform = IdentityTransform, std::array<float, 9> whiteBalance = IdentityTransform,
    bool rotate180 = false);

  /// @brief Override to also combine the RGB to YUV conversion matrix.
  bool Convert(uint16_t* inImage, std::vector<OutputPlane> outImage) override;

  //=================================================================
  // Static RGB to YUV conversion coefficient presets.

  /// Conversion coefficients for BT.601 full-scale YUV conversion.  The BT.601 standard
  /// produces Y in the range 16-235 and U,V in the range 16-240, but these coefficients
  /// scale that to the full 0-255 range for 8-bit video.
  static std::array<float, 9> BT601FullScale;

  /// Conversion coefficients for monochrome full-scale output using the same Y conversion as BT601FullScale.
  static std::array<float, 9> MonochromeFullScale;

protected:
  std::array<float, 9> m_RGB2YUV; ///< Conversion coefficients for RGB to YUV conversion.

  /// @brief Combine the color transform and white balance matrices along with YUV into a single matrix.
  void CombineMatrices() override;
};

/// @brief Resamples an incoming BA10 image to a different size using the specified resampling approach.
class BA10_Resampler {
public:
  /// @brief List of resampling approaches.
  enum class ResamplingApproach {
    NEAREST  ///< Use the nearest pixel to re-sample the image. This is fast but may result in lower quality.
  };

  /// @brief Constructor that sets the parameters for the resampling operation.
  /// @details By default, this will use CUDA conversion on stream 0 and device pointers should be
  /// passed into the Resample() function.  To use CPU conversion, or to use a different CUDA stream,
  /// call SetUseCUDA() after construction.
  /// It will always map the whole input image to the whole output image, even if their aspect ratios
  /// are different.
  /// @param inWidth Width of the input image in single pixels (one Bayer channel per pixel). Must be even.
  /// @param inHeight Height of the input image in single pixels (one Bayer channel per pixel). Must be even.
  /// @param inStride Stride (number of bytes per row) of the input image.
  /// @param outWidth Width of the output image in single pixels (one Bayer channel per pixel). Must be even.
  ///        May be higher or lower than the input size.
  /// @param outHeight Height of the output image in single pixels (one Bayer channel per pixel). Must be even.
  ///        May be higher or lower than the input size.
  /// @param outStride Stride (number of bytes per row, not pixels) of the output image.
  /// @param approach Resampling approach to use.
  BA10_Resampler(uint16_t inWidth, uint16_t inHeight, uint16_t inStride,
    uint16_t outWidth, uint16_t outHeight, uint16_t outStride, ResamplingApproach approach);

  /// @brief Set whether to use CUDA for conversion or not and which CUDA stream to use if so.
  /// @param useCUDA True to use CUDA for conversion, false to use CPU.
  /// @param stream CUDA stream to use for conversion if useCUDA is true.
  virtual void SetUseCUDA(bool useCUDA, cudaStream_t stream = nullptr);

  /// @brief Resample an incoming BA10 image to a different size.
  /// @param inImage CPU or CUDA pointer to the first pixel in the input image to read from.
  /// @param outImage CPU or CUDA Pointer to the first pixel in the output image to write to.
  ///        The caller is responsible for allocating sufficient memory for the output image.
  /// @return True if the resampling was successful, false otherwise.
  bool Resample(uint16_t* inImage, uint16_t* outImage);

  /// @brief destructor.
  virtual ~BA10_Resampler() = default;

protected:
  uint16_t m_inWidth;   ///< Width of the input image in single pixels (one Bayer channel per pixel).
  uint16_t m_inHeight;  ///< Height of the input image in single pixels (one Bayer channel per pixel).
  uint16_t m_inStridePixels;  ///< Stride (number of pixels per row) of the input image.
  uint16_t m_outWidth;   ///< Width of the output image in single pixels (one Bayer channel per pixel).
  uint16_t m_outHeight;  ///< Height of the output image in single pixels (one Bayer channel per pixel).
  uint16_t m_outStridePixels;  ///< Stride (number of pixels per row) of the output image.
  ResamplingApproach m_approach; ///< Resampling approach to use.
  bool m_useCUDA;               ///< True to use CUDA for conversion, false to use CPU.
  cudaStream_t m_cudaStream;    ///< CUDA stream to use for conversion if m_useCUDA is true.
};

/// @brief Test function to verify all classes defined here.
/// @return Empty string if successful, or an error message if not.
std::string BA10_Converter_Test();
