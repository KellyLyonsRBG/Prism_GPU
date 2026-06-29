// Copyright (c) 2025-2026 Transformative Optics Corporation. All rights reserved.

#include "Clipper.h"
#include "BA10_converters.h"
#include "TSQueue.tcc"
#include "TMAEncoder.h"
#include "NvBuffer.h"
#include <vector>
#include <iostream>
#include <fstream>
#include <list>
#include <mutex>
#include <atomic>
#include <chrono>
#include <thread>
#include <string.h> // For memset
#include <fcntl.h>
#include <unistd.h> // For fork, pipe, read, write, close
#include <sys/types.h>
#include <sys/wait.h> // For waitpid
#include <signal.h>
#include <sys/ioctl.h>
#include <linux/videodev2.h>
#include <libv4l2.h>
#include <sys/mman.h>	// For mmap

// Custom controls for the camera being used on the Phase-1 FieldCam system
#define V4L2_CID_BYPASS_MODE  0x009a2064
#define V4L2_CID_FRAME_RATE   0x009a200b
#define V4L2_CID_SENSOR_MODE  0x009a2008

// Map buffers
struct Buffer {
  void* start;
  size_t length;
};

class Clipper::Clipper_Private {
public:
  Clipper_Private(Clipper* parent)
    : m_parent(parent)
    , m_directOutputFile("")
  {
    // Create a CUDA stream to use for the GetMostRecentImage() function so that we don't need to create a new stream each time.
    auto res = cudaStreamCreate(&m_getMostRecentImageStream);
    if (res != cudaSuccess) {
      m_getMostRecentImageStream = nullptr;
      std::cerr << "Clipper::Clipper_Private::Clipper_Private(): Failed to create CUDA stream for GetMostRecentImage()." << std::endl;
    }

    // Make the TMAEncoder that we'll use to compress the data for all of our streams.
    TMAEncode::TMAEncoder::TMAEncoderConstructorParams params(m_parent->m_width, m_parent->m_height);
    try {
      m_encoder = std::make_shared<TMAEncode::TMAEncoder>(params);
    }
    catch (const std::runtime_error& e) {
      if (m_parent->m_verbosity >= 0) {
        std::cerr << "Clipper::Clipper_Private: Failed to create TMAEncoder: " << e.what() << std::endl;
      }
      m_encoder = nullptr;
    }
  }

  ~Clipper_Private() {
    if (m_getMostRecentImageStream) {
      cudaStreamDestroy(m_getMostRecentImageStream);
    }
  }

  //======================================================================
  Clipper* m_parent;    ///< Pointer to the parent Clipper instance

  /// Used to allocate buffers from a pool that will be repleneshed when they are released.
  std::shared_ptr<ImageBuffer_allocator> m_allocator;

  int m_fd;     ///< File descriptor used to access the camera

  /// @brief NvBuffer objects created to hold the information needed by the m_buffers below.
  std::vector<NvBuffer*> m_nvBuffers;

  /// @brief Buffers looked up by the v4l2_buffer index that hold a memory-mapped frame.
  /// There is one of these for each buffer requested from the camera.
  std::vector<std::shared_ptr<TMAEncode::Buffer>> m_buffers;

  /// @brief thread-safe queue for sending buffer indices to the copy thread.
  acl::TSQueue<uint32_t> m_copyQueue;

  /// @brief Thread for reading frames from the thread-safe queue and copying them to the image queue.
  void CopyThreadFunction();
  std::list< std::shared_ptr<std::thread> > m_copyThreads; ///< Threads for copying frames from the queue
  std::atomic<bool> m_copyThreadQuit; ///< Flag to signal the copy threads to quit

  std::mutex m_queueMutex;  ///< Ensure that two threads are not queueing or dequeueing at the same time

  /// @brief Boolean to tell all of the stream threads to quit.
  std::atomic_bool m_streamThreadsQuit{false};
  std::list< std::shared_ptr<std::thread> > m_streamThreads; ///< Threads for streaming clips to the client applications
  std::mutex m_streamThreadsMutex; ///< Mutex to protect access to the stream threads

  /// CUDA stream to use within GetMostRecentImage() so that we don't need to make a new stream each time.
  cudaStream_t m_getMostRecentImageStream;

  /// @brief Direct output file to use for all file writes to avoid leaking memory
  TMAEncode::Direct_Output_File m_directOutputFile;

  /// @brief TMA encoder to use for all encoding to avoid leaking memory
  std::shared_ptr<TMAEncode::TMAEncoder> m_encoder;
  std::mutex m_encoderMutex; ///< Mutex to protect access to the encoder, since it is not thread-safe.
};

void Clipper::Clipper_Private::CopyThreadFunction()
{
  // Make a CUDA stream to use for the copies in this thread.
  cudaStream_t stream;
  cudaStreamCreate(&stream);

  while (!m_copyThreadQuit) {
    // We may not have a buffer because we've been starved by other threads
    uint32_t bufIndex;
    if (m_copyQueue.dequeue(bufIndex, 20)) {

      TimedImageBuffer timedBuffer;
      // Read into a pre-allocated buffer to avoid dynamic memory allocation in the thread.
      timedBuffer.buffer = m_allocator->get_buffer(); // Allocate a new buffer from the pool

      // Find the information on the plane we're copying into.
      auto planes = m_buffers[bufIndex]->mapCUDA();
      if (planes.size() != 1) {
        if (m_parent->m_verbosity >= 0) {
          std::cerr << "Clipper::Clipper_Private::CopyThreadFunction(): Expected exactly 1 plane from the buffer mapping, but got " << planes.size() << std::endl;
        }
        m_buffers[bufIndex]->unmapCUDA();
        continue; // Skip this buffer and try the next one.
      }

      // Copy from mapped CUDA buffer to mapped CUDA buffer.
      // This competes with the work being done by the conversion thread -- when we have 4 copy threads
      // we sometimes drop below 240 fps but complete the clip write a bit faster than when we have 6 threads (when we
      // keep up with 240 fps but longer write times).
      cudaMemcpyAsync(timedBuffer.buffer.get(), planes[0].ptr, m_parent->m_frameSize, cudaMemcpyDeviceToDevice, stream);
      cudaStreamSynchronize(stream); // Wait for the copy to finish before we pass the buffer on.

      // Unmap the Buffer from CUDA.
      m_buffers[bufIndex]->unmapCUDA();

      // Reconstruct the buffer structure for re-queueing
      struct v4l2_plane planes_array[MAX_PLANES];
      memset(planes_array, 0, sizeof(planes_array));

      struct v4l2_buffer buf = {};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      buf.index = bufIndex;
      buf.length = 1;
      buf.m.planes = planes_array;

      // Put the buffer back
      std::lock_guard<std::mutex> lock(m_queueMutex);
      if (ioctl(m_fd, VIDIOC_QBUF, &buf) < 0) {
        if (m_parent->m_verbosity >= 0) {
          std::cerr << "Clipper::Clipper_Private::CopyThreadFunction(): Could not requeue buffer on "
            << m_parent->m_cameraDevice << std::endl;
        }
        break;
      }
      // Update the timestamp of the timed buffer to the current time.
      timedBuffer.timestamp = std::chrono::steady_clock::now();
      // Add the buffer to the image queue, ensuring that we don't let it get too long.
      {
        std::lock_guard<std::mutex> lock(m_parent->m_imageQueueMutex);
        m_parent->m_imageQueue.push_back(timedBuffer);
        // If the queue is larger than the maximum size, remove the oldest element.
        while (m_parent->m_imageQueue.size() > m_parent->m_imageQueueMaxSize) {
          m_parent->m_imageQueue.pop_front();
        }
      }
    }

  }

  // Clean up the CUDA stream
  cudaStreamDestroy(stream);
}

/// @brief Implementaion class for the ImageStream base class.
class ImageStream_Private : public Clipper::ImageStream {
public:
  /// @brief Constructor for the ImageStream_Private class.
  /// @param globalQuit Reference to the atomic boolean that signals all streams to quit when set to true.
  /// @param streamMutex Reference to the mutex that protects access to the stream thread.
  /// @param sd The description of the stream, including the requested frame size, format, and frame rate.
  /// @param outputQueue Shared pointer to the thread-safe queue that the stream thread will use to send frames to the client application.
  /// @param useGPUBuffers Whether to use GPU buffers for the output frames. If true, the stream thread will
  ///        allocate GPU buffers to write to. If false, it will allocate pinned CPU buffers.
  ImageStream_Private(std::shared_ptr<Clipper::Clipper_Private> parent, Clipper::StreamDescription const& sd,
    std::shared_ptr< acl::TSQueue<Clipper::ImageFrame> > outputQueue, bool useGPUBuffers);

  /// @brief Destructor
  ~ImageStream_Private();

  /// @brief Thread function for the stream thread. This function will run in a separate thread and will read frames from the image queue, convert them to the requested format and size, and send them to the client application through the output queue.
  void StreamThreadFunction();
  std::shared_ptr<std::thread> m_streamThread; ///< Thread for streaming clips to the client applications

  Clipper::StreamDescription m_streamDescription; ///< Description of the stream, including the requested frame size, format, and frame rate.
  /// Shared pointer to the thread-safe queue that the stream thread will use to send frames to the client application.
  std::shared_ptr< acl::TSQueue<Clipper::ImageFrame> > m_outputQueue;
  std::atomic_bool m_localQuit; ///< Local flag to signal this stream thread to quit, set to true when the destructor is called.
  std::shared_ptr<Clipper::Clipper_Private> m_parent; ///< Pointer to the parent Clipper_Private instance, used to access shared data such as the image queue and the global quit flag.
  bool m_useGPUBuffers; ///< Whether to use GPU buffers for the output frames.
};

ImageStream_Private::ImageStream_Private(std::shared_ptr<Clipper::Clipper_Private> parent, Clipper::StreamDescription const& sd,
  std::shared_ptr< acl::TSQueue<Clipper::ImageFrame> > outputQueue, bool useGPUBuffers)
  : m_streamDescription(sd)
  , m_outputQueue(outputQueue)
  , m_localQuit(false)
  , m_parent(parent)
  , m_useGPUBuffers(useGPUBuffers)
{
  // Start the stream thread for streaming clips to the client applications.
  m_streamThread = std::make_shared<std::thread>(std::thread(&ImageStream_Private::StreamThreadFunction, this));
}

ImageStream_Private::~ImageStream_Private()
{
  // Stop the stream thread and wait for it to finish.
  // Do this inside a mutex to avoid having the thread state changed by the parent class while we are trying to join it.
  {
    std::lock_guard<std::mutex> lock(m_parent->m_streamThreadsMutex);
    m_localQuit = true;
    if (m_streamThread->joinable()) {
      m_streamThread->join();
    }
  }
}

void ImageStream_Private::StreamThreadFunction()
{
  /// @todo Make a buffer pool of frames and allocate them so that we don't need to continually allocate.
  /// They will be returned to a free store when their shared_ptr goes out of scope.

  // Compute the locations and sizes needed to convert the frames to the requested size.

  // Ensure that the requested output size is even, since the conversion and resampling code assumes even sizes.
  if (m_streamDescription.width % 2 != 0 || m_streamDescription.height % 2 != 0) {
    std::cerr << "Clipper::ImageStream_Private::StreamThreadFunction(): The requested output size must be even, but got width="
      << m_streamDescription.width << " and height=" << m_streamDescription.height << "." << std::endl;
    return;
  }

  // Stride of the input image in bytes, which is the width of the camera source.
  // This offsets a uint16_t pointer, so it is in units of colors, not bytes.
  size_t inputStridePixels = m_parent->m_parent->m_width;
  size_t inputStrideBytes = inputStridePixels * sizeof(uint16_t);

  // Find the pixel size for the base portion of the output format.
  uint32_t outputPixelSize;
  size_t outBufferSize;
  switch (m_streamDescription.format) {
  case Clipper::ImageFormat::RGB8:
  case Clipper::ImageFormat::BGR8:
    outputPixelSize = 3;
    outBufferSize = m_streamDescription.width * m_streamDescription.height * outputPixelSize;
    break;
  case Clipper::ImageFormat::YUV_NV12:
    outputPixelSize = 1;
    outBufferSize = m_streamDescription.width * m_streamDescription.height * 3 / 2;
    break;
  default:
    std::cerr << "Clipper::ImageStream_Private::StreamThreadFunction(): Unsupported image format requested." << std::endl;
    return;
  }
  size_t outputStride = m_streamDescription.width * outputPixelSize;

  // Find the offset in pixels to start reading from in the input image and the offset to start writing to in the
  // converted image (before any resampling).  If the requested size on one dimension is larger than the camera source,
  // we pad it by half the overage, but if it is smaller, we crop the input image by half the overage.
  uint32_t inputXOffset = 0;
  uint32_t inputYOffset = 0;
  uint32_t outputXOffset = 0;
  uint32_t outputYOffset = 0;
  uint32_t convertWidth = m_parent->m_parent->m_width;
  uint32_t convertHeight = m_parent->m_parent->m_height;
  size_t convertStrideBytes = inputStrideBytes;

  // Now determine whether we should resample the image. If so, we adjust the relevant sizes and allocate a
  // buffer to hold the resampled image.
  bool resample = (m_streamDescription.width > 0 && m_streamDescription.width < m_parent->m_parent->m_width) &&
    (m_streamDescription.height > 0 && m_streamDescription.height < m_parent->m_parent->m_height);

  // Resampler if we need one.
  std::shared_ptr<BA10_Resampler> resampler;

  /// Buffer to hold the resampled image if we need to resample.  This will be in GPU memory.
  std::shared_ptr<uint16_t> resampleBuffer;
  if (resample) {
    // Allocate a buffer to write the resampled image into, which will be used as a source buffer rather than
    // the camera image itself. Use a shared_ptr with a custom deleter to ensure that the buffer is freed when we are done,
    // even if we exit early due to an error.
    uint16_t* ptr = nullptr;
    cudaError res = cudaMalloc(&ptr, inputStrideBytes * m_parent->m_parent->m_height * 3 / 2);
    if (res != cudaSuccess) {
      std::cerr << "Clipper::ImageStream_Private::StreamThreadFunction(): Failed to allocate resampling buffer." << std::endl;
      return;
    }
    resampleBuffer = std::shared_ptr<uint16_t>(ptr, [](uint16_t* p) {
      if (p) { cudaFree(p); }
      });

    // We're going to resample a subset of the input image whose aspect ratio matches the aspect ratio of the output
    // image.  Compute the size of that subset and the stride for it.  This will be used in the initial resampling call,
    // then there will be a 1-1 mapping from that subset to the output image in the conversion call.

    // First figure out whether we're going to be limited by the width or the height when we do the resampling,
    // which determines how we compute the input and output offsets and sizes.
    float inputAspect = static_cast<float>(m_parent->m_parent->m_width) / m_parent->m_parent->m_height;
    float outputAspect = static_cast<float>(m_streamDescription.width) / m_streamDescription.height;
    convertWidth = m_streamDescription.width;
    convertHeight = m_streamDescription.height;
    convertStrideBytes = convertWidth * sizeof(uint16_t);
    uint32_t sampleInputWidth, sampleInputHeight;
    if (inputAspect > outputAspect) {
      // If the input aspect ratio is wider than the output aspect ratio, then we will be limited by the height
      // and will crop the width of the input image.
      sampleInputHeight = m_parent->m_parent->m_height;
      sampleInputWidth = static_cast<uint32_t>(std::round(m_parent->m_parent->m_height * outputAspect));
      inputXOffset = (m_parent->m_parent->m_width - sampleInputWidth) / 2;
    } else {
      // If the input aspect ratio is narrower than the output aspect ratio, then we will be limited by the width
      // and will crop the height of the input image.
      sampleInputWidth = m_parent->m_parent->m_width;
      sampleInputHeight = static_cast<uint32_t>(std::round(m_parent->m_parent->m_width / outputAspect));
      inputYOffset = (m_parent->m_parent->m_height - sampleInputHeight) / 2;
    }

    // Ensure that our offsets are even since the resampling code assumes even sizes and offsets.
    inputXOffset -= inputXOffset % 2;
    inputYOffset -= inputYOffset % 2;

    resampler = std::make_shared<BA10_Resampler>(sampleInputWidth, sampleInputHeight, inputStrideBytes,
      m_streamDescription.width, m_streamDescription.height, m_streamDescription.width * sizeof(uint16_t),
      m_streamDescription.resamplingApproach);
  } else {
    // If we're not resampling, then we compute the offsets and sizes for cropping or padding the input and output images.
    if (m_streamDescription.width > m_parent->m_parent->m_width) {
      outputXOffset = (m_streamDescription.width - m_parent->m_parent->m_width) / 2;
    } else {
      inputXOffset = (m_parent->m_parent->m_width - m_streamDescription.width) / 2;
      convertWidth = m_streamDescription.width;
    }
    if (m_streamDescription.height > m_parent->m_parent->m_height) {
      outputYOffset = (m_streamDescription.height - m_parent->m_parent->m_height) / 2;
    } else {
      inputYOffset = (m_parent->m_parent->m_height - m_streamDescription.height) / 2;
      convertHeight = m_streamDescription.height;
    }
  }

  // Compute the stride for how many images to skip on the input stream to achieve the requested frame rate.
  // This will be 0 for the case where the rates are the same.
  uint32_t frameStride = 0;
  if (m_streamDescription.framesPerSecond > 0) {
    frameStride = static_cast<uint32_t>(std::floor(m_parent->m_parent->m_framesPerSecond / m_streamDescription.framesPerSecond));
    if (frameStride > 0) { --frameStride; }
  }

  // Create a CUDA stream for the conversion work in this thread.
  cudaStream_t stream;
  auto res = cudaStreamCreate(&stream);
  if (res != cudaSuccess) {
    return;
  }

  // Make a shared_ptr with a custom deleter to ensure that the stream is destroyed when we are done,
  // even if we exit early due to an error.
  std::shared_ptr<CUstream_st> streamPtr(stream, [](cudaStream_t s) {
    if (s) { cudaStreamDestroy(s); }
    });

  // Create a converter object based on the output types and the computed offsets and sizes.
  std::shared_ptr<BA10_Converter> converter;
  switch (m_streamDescription.format) {
  case Clipper::ImageFormat::RGB8:
    converter = std::make_shared<BA10_Converter_RGB8>(convertWidth, convertHeight, convertStrideBytes,
      m_parent->m_parent->m_colorCorrectionMatrix, m_parent->m_parent->m_whiteBalanceGains, m_parent->m_parent->m_rotate180);
    break;
  case Clipper::ImageFormat::BGR8:
    converter = std::make_shared<BA10_Converter_BGR8>(convertWidth, convertHeight, convertStrideBytes,
      m_parent->m_parent->m_colorCorrectionMatrix, m_parent->m_parent->m_whiteBalanceGains, m_parent->m_parent->m_rotate180);
    break;
  case Clipper::ImageFormat::YUV_NV12:
    converter = std::make_shared<BA10_Converter_NV12>(convertWidth, convertHeight, convertStrideBytes,
      m_parent->m_parent->m_YUVMatrix, m_parent->m_parent->m_colorCorrectionMatrix, m_parent->m_parent->m_whiteBalanceGains,
      m_parent->m_parent->m_rotate180);
    break;
  default:
    std::cerr << "Clipper::ImageStream_Private::StreamThreadFunction(): Unsupported image format requested." << std::endl;
    return;
  }
  converter->SetUseCUDA(true, stream);

  // Get a pointer to the last frame in the image queue to start with.  If we don't have any frames, wait until we do
  // or until we've been asked to quit.
  std::list<Clipper::TimedImageBuffer>::iterator b, e;
  do {
    std::this_thread::sleep_for(std::chrono::milliseconds(1)); // Sleep for a short time to avoid busy waiting
    std::lock_guard<std::mutex> lock(m_parent->m_parent->m_imageQueueMutex);
    b = m_parent->m_parent->m_imageQueue.begin();
    e = m_parent->m_parent->m_imageQueue.end();
  } while (!m_parent->m_streamThreadsQuit && !m_localQuit && b == e);
  std::list<Clipper::TimedImageBuffer>::iterator nextFrameIt = b;
  {
    std::list<Clipper::TimedImageBuffer>::iterator following = nextFrameIt;
    std::lock_guard<std::mutex> lock(m_parent->m_parent->m_imageQueueMutex);
    while (++following != e) {
      nextFrameIt++;
    }
  }

  // While we're not signaled globally or locally to quit, keep streaming frames to the client application.
  size_t framesSkipped = 0;
  while (!m_parent->m_streamThreadsQuit && !m_localQuit) {

    // Get the next frame from the image queue.  Skip frames as requested by frameStride.
    std::shared_ptr<uint16_t> buffer;
    std::chrono::steady_clock::time_point timestamp;
    {
      std::lock_guard<std::mutex> lock(m_parent->m_parent->m_imageQueueMutex);
      std::list<Clipper::TimedImageBuffer>::iterator following = nextFrameIt;
      // Don't run all the way to the end.
      /// @todo This will cause us to always be one frame behind. We may want a more sophisticated approach.
      if (++following != m_parent->m_parent->m_imageQueue.end()) {
        buffer = nextFrameIt->buffer;
        timestamp = nextFrameIt->timestamp;
        nextFrameIt++;
        if (frameStride > 0 && framesSkipped < frameStride) {
          framesSkipped++;
          buffer.reset(); // Don't use this buffer, which will cause us to skip it.
        } else {
          framesSkipped = 0;
        }
      }
    }
    if (!buffer) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1)); // Sleep for a short time to avoid busy waiting
      continue;
    }

    // Allocate a pinned-memory CPU buffer for the converted data and map it to GPU memory, getting both
    // pointers.
    uint8_t* pinnedBuffer;
    res = cudaHostAlloc(&pinnedBuffer, outBufferSize, cudaHostAllocMapped);
    if (res != cudaSuccess) {
      if (m_parent->m_parent->m_verbosity >= 0) {
        std::cerr << "Clipper: Failed to allocate pinned host memory buffer for streaming: " << cudaGetErrorString(res) << std::endl;
      }
      return;
    }
    uint8_t* GPUBuffer;
    res = cudaHostGetDevicePointer(&GPUBuffer, pinnedBuffer, 0);
    if (res != cudaSuccess) {
      if (m_parent->m_parent->m_verbosity >= 0) {
        std::cerr << "Clipper: Failed to get device pointer for streaming: " << cudaGetErrorString(res) << std::endl;
      }
      cudaFreeHost(pinnedBuffer);
      return;
    }

    // Convert the frame format from the camera format to the requested output format, cropping as needed on
    // either the input or output side.  Do this using CUDA to write directly into the conversion buffer in device memory.
    std::vector<OutputPlane> outputPlanes;
    OutputPlane outputPlane = { GPUBuffer + outputXOffset * outputPixelSize + outputYOffset * outputStride,
      uint16_t(outputStride) };
    outputPlanes.push_back(outputPlane);
    if (m_streamDescription.format == Clipper::ImageFormat::YUV_NV12) {
      // For NV12, we need to add a second plane for the UV data, which comes after the Y data in the buffer.
      // The UV section is half the size in width but has two bytes per pixel, so it has the same stride as the
      // Y section but starts after width*height bytes. The UV offsets are based on the half-pixel subsampling.
      OutputPlane uvPlane = { GPUBuffer + outputStride * m_streamDescription.height
                              + (outputXOffset >> 1) * 2 + (outputYOffset >> 1) * outputStride, uint16_t(outputStride) };
      outputPlanes.push_back(uvPlane);
    }

    if (resample) {
      // If we're resampling, we first resample from the camera image to the resampling buffer, then
      // convert 1-1 from the resampling buffer to the output buffer.
      if (!resampler->Resample(buffer.get() + inputXOffset + inputYOffset * inputStridePixels, resampleBuffer.get())) {
        std::cerr << "Clipper::ImageStream_Private::StreamThreadFunction(): Failed to resample frame: xOffset "
          << inputXOffset << ", yOffset " << inputYOffset << ", inputWidth " << convertWidth << ", inputHeight " << convertHeight
          << ", outputWidth " << m_streamDescription.width << ", outputHeight " << m_streamDescription.height
          << std::endl;
        cudaFreeHost(pinnedBuffer);
        return;
      }
      if (!converter->Convert(resampleBuffer.get(), outputPlanes)) {
        std::cerr << "Clipper::ImageStream_Private::StreamThreadFunction(): Failed to convert resampled frame." << std::endl;
        cudaFreeHost(pinnedBuffer);
        return;
      }
    } else {
      // If we're not resampling, we can convert directly from the camera image to the output image.
      if (!converter->Convert(buffer.get() + inputXOffset + inputYOffset * inputStridePixels, outputPlanes)) {
        std::cerr << "Clipper::ImageStream_Private::StreamThreadFunction(): Failed to convert frame: xOffsetIn "
          << inputXOffset << ", yOffsetIn " << inputYOffset << ", inputWidth " << convertWidth
      	  << ", inputHeight " << convertHeight
          << ", outputWidth " << m_streamDescription.width << ", outputHeight " << m_streamDescription.height
          << ", offsetXOut " << outputXOffset << ", offsetYOut " << outputYOffset
          << std::endl;
        cudaFreeHost(pinnedBuffer);
        return;
      }
    }

    // Make a shared_ptr to the pinned buffer that will automatically free it when we're done.  We always
    // have it free the pinned buffer, even if we're returing the GPU pointer.
    /// @todo We may want to make a pool of the pinned-memory buffers rather than continually allocating and freeing them.
    uint8_t* returnPtr = m_useGPUBuffers ? GPUBuffer : pinnedBuffer;
    std::shared_ptr<uint8_t> conversionBuffer = std::shared_ptr<uint8_t>(returnPtr, [pinnedBuffer](uint8_t* /*p*/) {
      cudaFreeHost(pinnedBuffer);
      });

    // Send the converted frame to the client application through the output queue.
    Clipper::ImageFrame outputFrame;
    outputFrame.buffer = conversionBuffer;
    outputFrame.timestamp = timestamp;
    outputFrame.width = m_streamDescription.width;
    outputFrame.height = m_streamDescription.height;
    outputFrame.stride = outputStride;
    outputFrame.format = m_streamDescription.format;
    m_outputQueue->enqueue(outputFrame);
  }
}

Clipper::Clipper(ConstructorArguments args)
  : m_cameraDevice(args.cameraDevice)
  , m_pastBufferSeconds(args.pastBufferSeconds)
  , m_framesPerSecond(args.framesPerSecond)
  , m_verbosity(args.verbosity)
  , m_colorCorrectionMatrix(args.colorCorrectionMatrix)
  , m_whiteBalanceGains(args.whiteBalanceGains)
  , m_YUVMatrix(args.YUVMatrix)
  , m_lastClipId(0)
  , m_imageQueueMaxSize(m_pastBufferSeconds* m_framesPerSecond) // Maximum size of the image queue
  , m_width(args.width)
  , m_height(args.height)
  , m_frameSize(m_width* m_height * sizeof(uint16_t)) // Size of a single frame in bytes
  , m_rotate180(args.rotate180)
  , m_readThreadQuit(false)
{
  m_private = std::make_shared<Clipper_Private>(this);

  // Start the thread that reads from the camera and stores the camera data into the buffer list.
  // Wait until we get at least 2 frames.
  m_readThread = std::thread(&Clipper::ReadThreadFunction, this);
  size_t frames = 0;
  do {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::lock_guard<std::mutex> lock(m_imageQueueMutex);
    frames = m_imageQueue.size();
  } while (frames < 2);
  if (m_verbosity >= 1) {
    std::cout << "Clipper::Clipper(): Got " << frames << " frames" << std::endl;
  }

  // Start the writing thread for writing clips.
  m_writeThreadQuit = false;
  m_writeThread = std::thread(&Clipper::WriteThreadFunction, this);

  // Start the reaper thread for active clips.
  m_activeClipReaperQuit = false;
  m_activeClipReaper = std::thread(&Clipper::ActiveClipReaperFunction, this);
}

Clipper::~Clipper()
{
  // Stop the active thread reaper and wait for it to finish.
  m_activeClipReaperQuit = true;
  if (m_activeClipReaper.joinable()) {
    m_activeClipReaper.join();
  }

  // Stop the read thread and wait for it to finish.
  m_readThreadQuit = true;
  if (m_readThread.joinable()) {
    m_readThread.join();
  }

  // Stop the write thread and wait for it to finish.
  m_writeThreadQuit = true;
  if (m_writeThread.joinable()) {
    m_writeThread.join();
  }

  // Delete the NvBuffer objects we created after we've gotten rid of the Buffer objects.
  m_private->m_buffers.clear();
  for (auto& nvBuffer : m_private->m_nvBuffers) {
    delete nvBuffer;
  }
  m_private->m_nvBuffers.clear();

  // Stop and streaming threads and wait for them to finish.  Do this inside
  // a mutex lock to prevent their destructors from changing their thread state while we are trying to join them.
  if (m_private) {
    std::lock_guard<std::mutex> lock(m_private->m_streamThreadsMutex);
    m_private->m_streamThreadsQuit = true;
    for (auto& thread : m_private->m_streamThreads) {
      if (thread->joinable()) {
        thread->join();
      }
    }
  }
}

void Clipper::ReadThreadFunction()
{
  // This function will read from the camera, compress the frames, and push them onto a queue.
  // It should run in a separate thread to avoid blocking the main application.

  if (m_verbosity >= 1) {
    std::cout << "Clipper::ReadThreadFunction(): Starting read thread for Clipper." << std::endl;
  }

  // Create a buffer pool for the image buffers.
  // The pool will allocate buffers of the size of a single frame. We want to keep twice the number of buffers
  // as required for previous frames per stream (to support storing frames after the trigger time), and we
  // want to support up to 2 simultaneous streams.
  size_t numBuffers = static_cast<size_t>(2 * 2 * m_imageQueueMaxSize);
  m_private->m_allocator = std::make_shared<ImageBuffer_allocator>(m_width, m_height, numBuffers);

  // Open the camera device(we leave configuration of the device up to the caller).
  unsigned int BUFFER_COUNT = 32; ///< Number of buffers to request from the camera (32 is max))

  m_private->m_fd = open(m_cameraDevice.c_str(), O_RDWR | O_NONBLOCK, 0);
  if (m_private->m_fd < 0) {
    if (m_verbosity >= 0) {
      std::cerr << "Clipper::ReadThreadFunction(): Could not open " << m_cameraDevice << std::endl;
    }
    return;
  }

  // Make a shared_ptr with a custom deleter to ensure that the camera device is closed when we are done,
  // even if we exit early due to an error.
  std::shared_ptr<int> fdPtr(&m_private->m_fd, [](int* fd) {
    if (*fd >= 0) { close(*fd); *fd = -1; }
    });

  // Set format. NOTE: If we don't do this, we don't get the correct frame rates even when the
  // camera have been set up via v4l2 to the correct mode.
  struct v4l2_format fmt = {};
  fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  fmt.fmt.pix.width = m_width;
  fmt.fmt.pix.height = m_height;
  fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_SGRBG10;
  fmt.fmt.pix.field = V4L2_FIELD_NONE;
  if (ioctl(m_private->m_fd, VIDIOC_S_FMT, &fmt) < 0) {
    if (m_verbosity >= 0) {
      std::cerr << "Clipper::ReadThreadFunction(): Could not set format on " << m_cameraDevice << std::endl;
    }
    close(m_private->m_fd);
    return;
  }

  // Request buffers
  struct v4l2_requestbuffers req = {};
  req.count = BUFFER_COUNT;
  req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  req.memory = V4L2_MEMORY_MMAP;  // Request as MMAP first
  if (ioctl(m_private->m_fd, VIDIOC_REQBUFS, &req) < 0) {
    if (m_verbosity >= 0) {
      std::cerr << "Clipper::ReadThreadFunction(): Could not request buffers on " << m_cameraDevice << std::endl;
    }
    return;
  }

  if (req.count < BUFFER_COUNT) {
    if (m_verbosity >= 0) {
      // Tell us if we got fewer than asked for, but continue anyway since we may be able to operate with fewer buffers.
      std::cout << "Clipper::ReadThreadFunction(): Camera " << m_cameraDevice << " only provided " << req.count << " buffers, but " << BUFFER_COUNT << " were requested." << std::endl;
    }
  }

  // Add an NvBuffer description and a Buffer object for each buffer we got from the camera.
  for (unsigned i = 0; i < req.count; ++i) {
    // Query the buffer from V4L2
    struct v4l2_buffer v4l2_buf = {};
    v4l2_buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    v4l2_buf.memory = V4L2_MEMORY_MMAP;
    v4l2_buf.index = i;

    if (ioctl(m_private->m_fd, VIDIOC_QUERYBUF, &v4l2_buf) < 0) {
      if (m_verbosity >= 0) {
        std::cerr << "Clipper::ReadThreadFunction(): Could not query buffer " << i << " on " << m_cameraDevice << std::endl;
      }
      return;
    }

    // Map the V4L2 buffer to user space
    void* mapped_addr = mmap(NULL, v4l2_buf.length, PROT_READ | PROT_WRITE, MAP_SHARED,
      m_private->m_fd, v4l2_buf.m.offset);
    if (mapped_addr == MAP_FAILED) {
      if (m_verbosity >= 0) {
        std::cerr << "Clipper::ReadThreadFunction(): Could not mmap buffer " << i << " on " << m_cameraDevice
          << " (errno: " << errno << ", " << strerror(errno) << ")" << std::endl;
      }
      return;
    }

    // Create NvBuffer with DMABUF capability
    NvBuffer::NvBufferPlaneFormat fmt;
    fmt.width = m_width;
    fmt.height = m_height;
    fmt.bytesperpixel = sizeof(uint16_t);
    fmt.stride = m_width * sizeof(uint16_t);
    fmt.sizeimage = fmt.stride * fmt.height;

    // Create NvBuffer - this will create a DMABUF internally
    NvBuffer* nvBuffer = new NvBuffer(V4L2_BUF_TYPE_VIDEO_CAPTURE, V4L2_MEMORY_MMAP, 1, &fmt, 0);
    nvBuffer->planes[0].fd = m_private->m_fd;  // Use V4L2 device fd
    nvBuffer->planes[0].length = v4l2_buf.length;
    nvBuffer->planes[0].data = static_cast<uint8_t*>(mapped_addr);
    nvBuffer->planes[0].bytesused = v4l2_buf.length;
    nvBuffer->planes[0].mem_offset = v4l2_buf.m.offset;

    m_private->m_nvBuffers.push_back(nvBuffer);

    // Create shared_ptr for v4l2_buffer
    struct v4l2_buffer* rawBuf = new v4l2_buffer;
    memcpy(rawBuf, &v4l2_buf, sizeof(v4l2_buf));
    auto bufPtr = std::shared_ptr<struct v4l2_buffer>(rawBuf,
      [](struct v4l2_buffer* p) noexcept {
        if (p) { delete p; }
      }
    );

    // Create the V4L2Buffer wrapper
    m_private->m_buffers.push_back(std::make_shared<TMAEncode::V4L2Buffer>(V4L2_MEMORY_MMAP, bufPtr, nvBuffer));

    // Queue buffer to V4L2
    if (ioctl(m_private->m_fd, VIDIOC_QBUF, &v4l2_buf) < 0) {
      if (m_verbosity >= 0) {
        std::cerr << "Clipper::ReadThreadFunction(): Could not queue buffer " << i << " on " << m_cameraDevice
          << " (errno: " << errno << ", " << strerror(errno) << ")" << std::endl;
      }
      return;
    }
  }

  // Spin up our copy threads.
  int NUM_COPY_THREADS = 6;    ///< The unused ones largely sit idle.  We need 6 rather than 4 when doing cudaMemCpy
  m_private->m_copyThreadQuit = false;
  for (int i = 0; i < NUM_COPY_THREADS; i++) {
    m_private->m_copyThreads.push_back(
      std::make_shared<std::thread>(std::thread(&Clipper::Clipper_Private::CopyThreadFunction, m_private))
    );
  }

  // Start streaming
  enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  if (ioctl(m_private->m_fd, VIDIOC_STREAMON, &type) < 0) {
    if (m_verbosity >= 0) {
      std::cerr << "Clipper::ReadThreadFunction(): Could not start streaming on " << m_cameraDevice << std::endl;
    }
    return;
  }

  // If our verbosity is 1 or higher, keep track of the number of frames read per second
  std::chrono::steady_clock::time_point lastPrintTime = std::chrono::steady_clock::now();
  size_t count = 0;

  /// This is the place where we'll store the image buffers read from the camera.
  while (!m_readThreadQuit) {

    // Read (with timeout if possible) from the camera device.
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(m_private->m_fd, &fds);
    struct timeval tv = { 2, 0 }; // 2s timeout
    int r = select(m_private->m_fd + 1, &fds, NULL, NULL, &tv);
    if (r == -1) {
      if (m_verbosity > 0) {
        std::cerr << "Clipper::ReadThreadFunction(): Error selecting on " << m_cameraDevice << std::endl;
        break;
      }
    }
    if (r == 0) {
      if (m_verbosity >= 0) {
        std::cerr << "Clipper::ReadThreadFunction(): Timeout waiting for data on " << m_cameraDevice << std::endl;
      }
      continue; // Timeout, try again
    }

    // Get the next buffer
    struct v4l2_plane planes[MAX_PLANES] = {};
    struct v4l2_buffer buf = {};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_DMABUF;
    buf.length = 1; // One plane
    buf.m.planes = planes;
    {
      std::lock_guard<std::mutex> lock(m_private->m_queueMutex);
      if (ioctl(m_private->m_fd, VIDIOC_DQBUF, &buf) < 0) {
        if (m_verbosity >= 0) {
          std::cerr << "Clipper::ReadThreadFunction(): Could not dequeue buffer on " << m_cameraDevice << std::endl;
        }
        break;
      }
    }

    // Push onto the queue for a copy thread to handle.
    m_private->m_copyQueue.enqueue(buf.index);

    count++;

    // Print the frame rate every second if verbosity is 1 or higher.
    if (m_verbosity >= 1) {
      auto now = std::chrono::steady_clock::now();
      auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - lastPrintTime).count();
      if (elapsed >= 1) { // Print every 1 seconds
        std::cout << "Clipper::ReadThreadFunction(): Frames read in the last second: " << count << std::endl;
        lastPrintTime = now; // Reset the last print time
        count = 0; // Reset the count
      }
    }

  } // End of while loop

  // Stop streaming
  if (ioctl(m_private->m_fd, VIDIOC_STREAMOFF, &type) < 0) {
    if (m_verbosity >= 0) {
      std::cerr << "Clipper::ReadThreadFunction(): Could not stop streaming on " << m_cameraDevice << std::endl;
    }
  }

  // Shut down our copy threads
  m_private->m_copyThreadQuit = true;
  for (auto it : m_private->m_copyThreads) {
    it->join();
  }

  // Release the buffers
  struct v4l2_requestbuffers reqbuf = { 0 };
  reqbuf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  reqbuf.memory = V4L2_MEMORY_MMAP;
  reqbuf.count = 0;  // This releases the buffers
  if (ioctl(m_private->m_fd, VIDIOC_REQBUFS, &reqbuf) == -1) {
    if (m_verbosity >= 0) {
      std::cerr << "Clipper::ReadThreadFunction(): Could not release buffers on " << m_cameraDevice << std::endl;
    }
  }
}

void Clipper::WriteThreadFunction()
{
  if (m_verbosity >= 1) {
    std::cout << "Clipper::WriteThreadFunction(): Starting write thread for Clipper." << std::endl;
  }
  // This function will write stored-in-memory clips to disk, using the ClipInfo information.
  // It quits when it is told to and there are no entries left to write.
  while (!m_writeThreadQuit || m_writeQueue.size() > 0) {
    // Wait for a new entry in the write queue.  Timeout so that we can check for the quit flag.
    std::shared_ptr<WriteClipInfo> info;
    if (m_writeQueue.peek(info, 1)) {
      auto startTime = std::chrono::steady_clock::now();

      // Convert the clip to compressed format and write it to disk.
      if (!ConvertCompressWrite(*info)) {
        if (m_verbosity >= 0) {
          std::cerr << "Clipper::WriteThreadFunction(): Failed to write clip with ID " << info->clip.clipId << std::endl;
        }
      }

      auto endTime = std::chrono::steady_clock::now();
      auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime).count();
      if (m_verbosity >= 1) {
        std::cout << "Clipper::WriteThreadFunction(): Finished writing clip ID " << info->clip.clipId
          << " in " << duration/1000.0 << " s" << std::endl;
      }

      // Dequeue the entry from the write queue now that we're done with it.  We do this here
      // and peek above so that the queue won't become empty until we're completely done with the
      // entry.
      m_writeQueue.dequeue(info);

      // Call the callback function if provided, whether the write was successful or not.
      if (info->clip.callback) {
        info->clip.callback(info->clip.clipId, info->clip.fileName, info->clip.duration, info->clip.userData);
      }
    }
  } // End of while loop
  if (m_verbosity >= 1) {
    std::cout << "Clipper::WriteThreadFunction(): Write thread for Clipper stopped." << std::endl;
  }
}

bool Clipper::ConvertCompressWrite(WriteClipInfo& info)
{
  // Grab and hold the encoder mutex to ensure that we don't have multiple threads trying to
  // use the encoder at the same time.
  std::lock_guard<std::mutex> lock(m_private->m_encoderMutex);

  // Ensure that our encoder has been created.
  if (!m_private->m_encoder) {
    if (m_verbosity >= 0) {
      std::cerr << "Clipper::ConvertCompressWrite: No encoder available." << std::endl;
    }
    return false;
  }

  // Open the file that we will write data to.
  m_private->m_directOutputFile.openNewFile(info.clip.fileName);
  if (!m_private->m_directOutputFile) {
    if (m_verbosity >= 0) {
      std::cerr << "Clipper: Failed to open file for writing: " << info.clip.fileName << std::endl;
    }
    return false;
  }

  // Create a CUDA stream for the conversion work in this thread.
  cudaStream_t stream;
  auto ret = cudaStreamCreate(&stream);
  if (ret != cudaSuccess) {
    if (m_verbosity >= 0) {
      std::cerr << "Clipper: Failed to create CUDA stream: " << cudaGetErrorString(ret) << std::endl;
    }
    return false;
  }

  // Make a shared_ptr with a custom deleter to ensure that the stream is destroyed when we are done,
  // even if we exit early due to an error.
  std::shared_ptr<CUstream_st> streamPtr(stream, [](cudaStream_t s) {
    if (s) { cudaStreamDestroy(s); }
  });

  // Send all of the buffers to the encoder and then to disk after converting them to NV12 format.
  BA10_Converter_NV12 converter(m_width, m_height, m_width * sizeof(uint16_t),
    m_YUVMatrix, m_colorCorrectionMatrix, m_whiteBalanceGains, m_rotate180);
  converter.SetUseCUDA(true, stream);   // Set the CUDA stream for the converter.
  auto lastWriteTime = std::chrono::steady_clock::now();
  size_t count = 0;

  // We continue dequeueing buffers from the write queue until the queue is empty and the done flag
  // is set to true. For continuous writing, the done flag remains false until the end of the clip
  // is reached. For in-memory writing, the done flag is set to true after the last buffer is enqueued.
  while (!info.done || info.buffers.size() > 0) {

    // Once per second, print the frame rate we're processing if verbosity is 1 or higher.
    if (m_verbosity >= 1) {
      auto now = std::chrono::steady_clock::now();
      auto duration = std::chrono::duration_cast<std::chrono::seconds>(now - lastWriteTime).count();
      if (duration >= 1) {
        std::cout << "Clipper::ConvertCompressWrite(): Processing frame rate: " << count / duration << " fps" << std::endl;
        lastWriteTime = now;
        count = 0;
      }
    }

    // Grab the next buffer from the list, if there is one.  Timeout ten times per second so we
    // continually report timing.
    std::shared_ptr<uint16_t> buffer;
    if (!info.buffers.dequeue(buffer, 100)) {
      continue;
    }

    // We have a new buffer.
    count++;

    // Get an input buffer to put data into for the encoder.
    /// @todo Consider putting small waits in between calls to get the buffer.
    std::shared_ptr<TMAEncode::Buffer> inputBuffer;
    do {
      try {
        inputBuffer = m_private->m_encoder->getInputBuffer();
      }
      catch (const std::runtime_error& e) {
        if (m_verbosity >= 0) {
          std::cerr << "Clipper: Failed to get input buffer from encoder: " << e.what() << std::endl;
          return false;
        }
      }
    } while (!inputBuffer); // Wait until we get an input buffer

    // Convert the buffer to NV12 format and store it into the input buffer.
    std::vector<TMAEncode::Buffer::PlaneInfo> planeInfos = inputBuffer->mapCUDA();
    if (planeInfos.size() != 2) {
      if (m_verbosity >= 0) {
        std::cerr << "Clipper: Input buffer mapCUDA did not return 2 planes as expected" << std::endl;
      }
      return false;
    }
    std::vector<OutputPlane> outputPlanes;
    OutputPlane planeY = { planeInfos[0].ptr, static_cast<uint16_t>(planeInfos[0].stride) };
    OutputPlane planeUV = { planeInfos[1].ptr, static_cast<uint16_t>(planeInfos[1].stride) };
    outputPlanes.push_back(planeY);
    outputPlanes.push_back(planeUV);
    converter.Convert(buffer.get(), outputPlanes);

    inputBuffer->unmapCUDA();

    // Send the buffer to the encoder.
    try {
      m_private->m_encoder->addFrame(inputBuffer);
    } catch (const std::runtime_error& e) {
      if (m_verbosity > 0) {
        std::cerr << "Clipper: Failed to add frame for encoding: " << e.what() << std::endl;
        return false;
      }
    }

    // While we have output buffers, write them to disk.
    while (true) {
      std::shared_ptr<TMAEncode::Buffer> outputBuffer = m_private->m_encoder->getEncodedFrame();
      if (!outputBuffer) {
        // No more output buffers ready
        break;
      }
      // Write the encoded data to the output file
      std::vector<TMAEncode::Buffer::PlaneInfo> planeInfos = outputBuffer->mapCPU();
      if (planeInfos.size() == 0) {
        if (m_verbosity > 0) {
          std::cerr << "Clipper: Output buffer mapCPU returned no planes" << std::endl;
        }
        return false;
      }
      uint8_t* dataPtr = planeInfos[0].ptr;
      if (!dataPtr) {
        if (m_verbosity > 0) {
          std::cerr << "Clipper: Output buffer does not have CPU data pointer available" << std::endl;
        }
        return false;
      }
      m_private->m_directOutputFile.write(reinterpret_cast<char*>(dataPtr), planeInfos[0].size);
      outputBuffer->unmapCPU();
    }
  }

  // Wait for and write all encoded buffers.
  if (m_verbosity >= 1) {
    std::cout << "Clipper::ConvertCompressWrite(): Finished processing buffers." << std::endl;
  }
  while (!m_private->m_encoder->allFramesRetrieved()) {
    std::shared_ptr<TMAEncode::Buffer> outputBuffer = m_private->m_encoder->getEncodedFrame();
    if (outputBuffer) {
      // Write the encoded data to the output file
      std::vector<TMAEncode::Buffer::PlaneInfo> planeInfos = outputBuffer->mapCPU();
      if (planeInfos.size() == 0) {
        if (m_verbosity >= 0) {
          std::cerr << "Clipper: Output buffer mapCPU returned no planes" << std::endl;
        }
        return false;
      }
      uint8_t* dataPtr = planeInfos[0].ptr;
      if (!dataPtr) {
        if (m_verbosity >= 0) {
          std::cerr << "Clipper: Output buffer does not have CPU data pointer available" << std::endl;
        }
        return false;
      }
      m_private->m_directOutputFile.write(reinterpret_cast<char*>(dataPtr), planeInfos[0].size);
      outputBuffer->unmapCPU();
    }
    // Sleep a bit to avoid eating a lot of CPU
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  m_private->m_directOutputFile.close();

  // Restart our encoder for the next clip.
  if (!m_private->m_encoder->restart()) {
    if (m_verbosity >= 0) {
      std::cerr << "Clipper: Failed to restart encoder for next clip" << std::endl;
    }
    return false;
  }

  if (m_verbosity >= 1) {
    std::cout << "Clipper::ConvertCompressWrite(): Write task finished" << std::endl;
  }

  return true;
}

int32_t Clipper::TriggerClip(float deltaSeconds, float clipDurationSeconds, std::string outFileName,
                             ClipCallbackFunction callback, void* userData,
                             bool continuous)
{
  if (deltaSeconds < 0 || deltaSeconds > m_pastBufferSeconds) {
    if (m_verbosity >= 0) {
      std::cerr << "Clipper::TriggerClip() called with out of range deltaSeconds" << std::endl;
    }
    return -1;
  }

  // If this is a continuous clip, we need to ensure that there is not already a clip of any kind
  // active.  If this is not a continuous clip, we need to ensure that there is not already a
  // continuous clip active.
  {
    std::lock_guard<std::mutex> lock(m_activeClipMutex);
    if (continuous) {
      // We can't have any clips either queueing frames or writing frames.
      if (!m_activeClips.empty() || m_writeQueue.size() > 0) {
        if (m_verbosity >= 0) {
          std::cerr << "Clipper::TriggerClip(): Cannot start a continuous clip while another clip is active." << std::endl;
        }
        return -2;
      }
    } else {
      for (auto& it : m_activeClips) {
        if (it->clip.continuous) {
          if (m_verbosity >= 0) {
            std::cerr << "Clipper::TriggerClip(): Cannot start a non-continuous clip while a continuous clip is active." << std::endl;
          }
          return -2;
        }
      }
    }
  }

  m_lastClipId++; // Increment clip ID for the next clip

  // Start a new clip thread, adding it to the list of active threads.
  std::shared_ptr<ActiveClipInfo> entry = std::make_shared<ActiveClipInfo>();
  entry->clip.clipId = m_lastClipId;
  entry->clip.fileName = outFileName;
  entry->clip.deltaSeconds = deltaSeconds;
  entry->clip.duration = clipDurationSeconds;
  entry->clip.callback = callback;
  entry->clip.userData = userData;
  entry->clip.continuous = continuous;
  entry->done = false; // Initialize the isDone flag to false

  // Start the clip thread.
  entry->thread = std::make_shared<std::thread>(std::thread(&Clipper::ClipThreadFunction, this, std::ref(*entry)));

  // Add the new clip entry to the list of active clips.
  std::lock_guard<std::mutex> lock(m_activeClipMutex);
  m_activeClips.emplace_back(entry);
  if (m_verbosity >= 1) {
    std::cout << "Clipper::TriggerClip(): Triggered clip with ID " << m_lastClipId << ", duration: " << clipDurationSeconds
              << "(s), continuous: " << (continuous ? "true" : "false")
              << ", file: " << outFileName << std::endl;
  }

  return m_lastClipId;
}

bool Clipper::StopClip(int32_t clipId)
{
  // Find the clip with the given ID in the active clips list and set its duration to zero.
  std::lock_guard<std::mutex> lock(m_activeClipMutex);
  for (auto& it : m_activeClips) {
    if (it->clip.clipId == clipId) {
      // Set the duration to zero to stop the clip.
      /// @todo We should make the duration atomic to ensure updates, but then it can't be used with = operator
      it->clip.duration = 0.0f; // Set the duration to zero to stop the clip
      if (m_verbosity >= 1) {
        std::cout << "Clipper::StopClip(): Stopping clip with ID " << clipId << std::endl;
      }
      return true; // Successfully asked the clip to stop
    }
  }

  // Could not find the clip with the given ID, so return false.
  return false;
}

void Clipper::ClipThreadFunction(ActiveClipInfo& clipInfo)
{
  if (m_verbosity >= 1) {
    std::cout << "Clipper::ClipThreadFunction(): Starting thread for clip " << clipInfo.clip.clipId << std::endl;
  }

  // Compute the start time and end time of the clip.
  auto start = std::chrono::steady_clock::now() -
    std::chrono::microseconds(static_cast<int64_t>(clipInfo.clip.deltaSeconds * 1e6));

  // Find an iterator to the first frame in the image queue that we should write because it is at or before our
  // start time.  If we don't find one, use the last entry in the list.
  std::list<TimedImageBuffer>::iterator current;
  {
    std::lock_guard<std::mutex> lock(m_imageQueueMutex);

    current = m_imageQueue.begin();

    // If there are no entries in the list, we give up.
    if (current == m_imageQueue.end()) {
      clipInfo.done = true;
      return;
    }

    auto next = current; next++;
    while (next != m_imageQueue.end() && current->timestamp < start) { current = next; next++; }
  }

  // Fill in a structure needed to pass to the write thread via its queue.
  std::shared_ptr<WriteClipInfo> wci = std::make_shared<WriteClipInfo>();
  wci->clip = clipInfo.clip;

  // If we're in continuous mode, mark the done flag as false and push an entry onto the write queue.
  if (clipInfo.clip.continuous) {
    wci->done = false;
    m_writeQueue.enqueue(wci, true);
  }

  // Fill in frames from the image queue until we've reached our desired duration or the read thread has
  // been told to quit (so we won't be getting any more frames).  If we get to the end of the available
  // images, sleep a bit and try again.
  std::chrono::steady_clock::time_point end;
  do {
    // Recompute end here because the duration may be modified by a stop() call
    end = start + std::chrono::microseconds(static_cast<int64_t>(clipInfo.clip.duration * 1e6));

    // Grab buffers until we reach the end of the current list or the desired time.
    {
      std::lock_guard<std::mutex> lock(m_imageQueueMutex);
      auto next = current; next++;
      while (current->timestamp <= end && next != m_imageQueue.end()) {
        wci->buffers.enqueue(current->buffer, true);
        current = next; next++;
      }
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  } while (!m_readThreadQuit && current->timestamp < end);

  // Adjust the duration to match the actual duration.  Compute this as the time in fracional seconds between the
  // time of the current entry and the start time.
  wci->clip.duration = std::chrono::duration_cast<std::chrono::duration<double>>(current->timestamp - start).count();

  // Whether in continuous mode or not, we are done with this clip, so mark the done flag as true.
  wci->done = true;

  // Launch the write request by adding it to the tail of the queue, if we're not in continuous mode.
  if (!clipInfo.clip.continuous) {
    // For a memory-buffered clip, enqueue the whole list; we are done with the writes to the queue.
    m_writeQueue.enqueue(wci, true);
  }

  // Mark ourselves as done so the reaper will know to join us.
  clipInfo.done = true;

  if (m_verbosity >= 1) {
    std::cout << "Clipper::ClipThreadFunction(): Done with thread for clip " << clipInfo.clip.clipId << std::endl;
  }
}

void Clipper::ActiveClipReaperFunction()
{
  // Quit when the quit variable has been set and our list is empty.
  while (!m_activeClipReaperQuit || (m_activeClips.size() != 0)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    // See if any of the active threads have finished and remove them from the list.
    // Lock the mutex while doing this.
    std::lock_guard<std::mutex> lock(m_activeClipMutex);
    for (auto it = m_activeClips.begin(); it != m_activeClips.end();) {
      if ((*it)->done && (*it)->thread->joinable()) {
        (*it)->thread->join(); // Wait for the thread to finish

        it = m_activeClips.erase(it); // Remove the thread from the list
      } else {
        ++it; // Move to the next thread
      }
    }
  }
}

Clipper::ImageFrame Clipper::GetMostRecentImage(ImageFormat format, bool useGPUBuffers)
{
  ImageFrame ret;
  ret.width = m_width;
  ret.height = m_height;
  ret.format = format;

  size_t frameSize;
  switch (format) {
    case ImageFormat::RGB8:
    case ImageFormat::BGR8:
      ret.stride = m_width * 3; // RGB format has 3 bytes per pixel
      frameSize = m_width * m_height * 3;
      break;
    case ImageFormat::YUV_NV12:
      ret.stride = m_width; // Y plane has 1 byte per pixel
      frameSize = m_width * m_height * 3 / 2; // NV12 format has 1.5 bytes per pixel
      break;
    default:
      // Bad parameter, return an empty frame.
      return ret;
  }

  // See if we have any images in the queue.  If so, pull the info from the most-recent one.
  std::lock_guard<std::mutex> lock(m_imageQueueMutex);
  if (m_imageQueue.size() > 0) {
    auto it = m_imageQueue.back(); // Get the most recent image
    ret.timestamp = it.timestamp;

    // Allocate a pinned-memory CPU buffer for the converted data and map it to GPU memory, getting both
    // pointers.
    uint8_t* pinnedBuffer;
    auto res = cudaHostAlloc(&pinnedBuffer, frameSize, cudaHostAllocMapped);
    if (res != cudaSuccess) {
      if (m_verbosity >= 0) {
        std::cerr << "Clipper: Failed to allocate pinned host memory buffer: " << cudaGetErrorString(res) << std::endl;
      }
      return ret;
    }
    uint8_t* GPUBuffer;
    res = cudaHostGetDevicePointer(&GPUBuffer, pinnedBuffer, 0);
    if (res != cudaSuccess) {
      if (m_verbosity >= 0) {
        std::cerr << "Clipper: Failed to get device pointer: " << cudaGetErrorString(res) << std::endl;
      }
      cudaFreeHost(pinnedBuffer);
      return ret;
    }

    // Convert the buffer to the requested format.
    std::shared_ptr<BA10_Converter> converter;
    switch (format) {
      case ImageFormat::RGB8:
      {
        converter = std::make_shared<BA10_Converter_RGB8>(m_width, m_height, m_width * sizeof(uint16_t),
          m_colorCorrectionMatrix, m_whiteBalanceGains, m_rotate180);
      }
      break;
      case ImageFormat::BGR8:
      {
        converter = std::make_shared<BA10_Converter_BGR8>(m_width, m_height, m_width * sizeof(uint16_t),
          m_colorCorrectionMatrix, m_whiteBalanceGains, m_rotate180);
      }
      break;
      case ImageFormat::YUV_NV12:
      {
        converter = std::make_shared<BA10_Converter_NV12>(m_width, m_height, m_width * sizeof(uint16_t),
          m_YUVMatrix, m_colorCorrectionMatrix, m_whiteBalanceGains, m_rotate180);
      }
      default:
        // Bad parameter, return an empty frame.
        cudaFreeHost(pinnedBuffer);
        return ret;
    };
    OutputPlane outputPlane = { GPUBuffer, uint16_t(ret.stride) };
    converter->SetUseCUDA(true, m_private->m_getMostRecentImageStream);   // Set the CUDA stream for the converter.
    if (!converter->Convert(it.buffer.get(), { outputPlane })) {
      if (m_verbosity >= 0) {
        std::cerr << "Clipper: Failed to convert image buffer to requested format" << std::endl;
      }
      cudaFreeHost(pinnedBuffer);
      return ret;
    }

    // Make a shared_ptr to the pinned buffer that will automatically free it when we're done.  We always
    // have it free the pinned buffer, even if we're returing the GPU pointer.
    uint8_t* returnPtr = useGPUBuffers ? GPUBuffer : pinnedBuffer;
    ret.buffer = std::shared_ptr<uint8_t>(returnPtr, [pinnedBuffer](uint8_t* /*p*/) {
      cudaFreeHost(pinnedBuffer);
      });
  }

  // Return the frame info.  The buffer will be empty if we had no frames in the queue or if there was an error.
  return ret;
}

std::shared_ptr<Clipper::ImageStream> Clipper::CreateImageStream(StreamDescription sd,
  std::shared_ptr< acl::TSQueue<ImageFrame> > outputQueue, bool useGPUBuffers)
{
  if (!m_private) {
    if (m_verbosity >= 0) {
      std::cerr << "Clipper::CreateImageStream() called but Clipper is not properly initialized" << std::endl;
    }
    return nullptr;
  }

  // Ensure that there are an even number of pixels in the output (required for NV12 format or for resampling).
  // If not, return nullptr.
  if (sd.width % 2 != 0 || sd.height % 2 != 0) {
    if (m_verbosity >= 0) {
      std::cerr << "Clipper::CreateImageStream() called with odd dimensions, which is not supported for NV12 format" << std::endl;
    }
    return nullptr;
  }

  // Create an ImageStream that will stream images in the requested format with the requested delay.
  std::shared_ptr<ImageStream_Private> stream = std::make_shared<ImageStream_Private>(m_private, sd, outputQueue, useGPUBuffers);
  {
    std::lock_guard<std::mutex> lock(m_private->m_streamThreadsMutex);
    m_private->m_streamThreads.push_back(stream->m_streamThread);
  }
  return stream;
}

std::string Clipper_Test()
{
  return "@todo Implement tests.";

  return ""; // No errors
}
