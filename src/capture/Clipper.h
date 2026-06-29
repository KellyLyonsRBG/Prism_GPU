// Copyright (c) 2025 Transformative Optics Corporation. All rights reserved.

#pragma once

#include <cstdint>
#include <string>
#include <thread>
#include <atomic>
#include <list>
#include <mutex>
#include <memory>
#include <array>
#include "BufferPool.h"
#include "TSQueue.tcc"
#include "BA10_converters.h"

/// @brief Type for a callback function that is invoked when a clip is completed.
/// @param clipID The ID of the clip that was completed.  This is the same ID that was returned by TriggerClip.
/// @param outFileName The name of the output file that was created.
/// @param finalDuration The final duration of the clip in seconds.  If this is -1, the clip failed.
/// @param userData Optional user data that was passed to the TriggerClip function.
using ClipCallbackFunction = void(*)(int32_t clipID, std::string outFileName, float finalDuration, void* userData);

/// @brief Class to control the generation of clips from a camera source.
class Clipper {
public:

  /// @brief Structure to hold the arguments for the Clipper constructor, making it easy to expands without
  /// needing to change existing code that uses the constructor.
  struct ConstructorArguments {
    std::string cameraDevice = "/dev/video0"; ///< Camera device to capture frames from (e.g., /dev/video0).
    float pastBufferSeconds = 3;              ///< Number of seconds of past frames to keep in the buffer.
    float framesPerSecond = 240;              ///< Frames per second to capture from the camera source.
    int verbosity = 0;                        ///< Verbosity level for logging.
    uint32_t width = 1920;                    ///< Width of the frames captured from the camera source.
    uint32_t height = 960;                    ///< Height of the frames captured from the camera source.
    /// Color correction matrix to apply to the frames. This one was provided by Kate.
    /// The original matrix was in BGR order, so the top and bottom rows were swapped.
    std::array<float, 9> colorCorrectionMatrix = {
      1.41f, 0.00f, 0.00f,
      0.00f, 0.94f, 0.00f,
      0.00f, 0.00f, 1.50f
    };
    //std::array<float, 9> colorCorrectionMatrix = {
    //   1.0f,  0.0f,  0.0f,
    //   0.0f,  1.0f,  0.0f,
    //   0.0f,  0.0f,  1.0f
    //};
    //std::array<float, 9> colorCorrectionMatrix = {
    //   1.20f, -0.04f,  0.08f,
    //  -0.34f,  0.59f, -0.42f,
    //   0.10f,  0.00f,  1.46f
    //};
    std::array<float, 9> whiteBalanceGains = { ///< White balance gains to apply to the frames after color correction.
      1.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f,
      0.0f, 0.0f, 1.0f
    };
    //std::array<float, 9> colorCorrectionMatrix = {
    //  2.0379505335544215f, -0.26526274087639884f, -0.03473149121334511f,
    //  -0.2817823969375314f, 1.0183926952410685f, -0.01623448529284f,
    //  0.024138616183949545f, 0.3832794275804496f, 0.5698705641163327f
    //};
    //std::array<float, 9> whiteBalanceGains = { ///< White balance gains to apply to the frames after color correction.
    //  1.41f, 0.00f, 0.00f,
    //  0.00f, 0.94f, 0.00f,
    //  0.00f, 0.00f, 1.50f
    //};
    std::array<float, 9> YUVMatrix = BA10_Converter_NV12::BT601FullScale; ///< YUV conversion matrix to use when writing clips.
    bool rotate180 = true; ///< Whether to rotate the image 180 degrees during conversion.
  };

  /// @brief Constructor.
  /// @details This constructor initializes the Clipper class with the specified parameters. It opens
  /// the camera device and prepares the internal buffers for capturing frames. It starts a thread to
  /// read frames from the camera source and store them in a buffer for later use when generating clips.
  /// @todo Define a CameraSource class that is passed in, which provides an interface to get frames.
  /// @param args The arguments for the constructor, described above.
  Clipper(ConstructorArguments args);

  /// @brief Get the status from the constructor.
  /// @return A string containing the status from the constructor.  If the constructor was successful, this will be empty.
  std::string GetConstructorStatus() const { return m_constructorStatus; }

  /// @brief Trigger a clip to be generated.
  /// @details This function triggers the generation of a clip from the buffered frames.  It reads frames from the
  /// past and continues capturing frames until the specified duration is reached.  Multiple clips can be triggered
  /// that overlap one another, but this will eventually overload the system.
  /// @param deltaSeconds The number of seconds to capture before the clip is triggered.  This must be
  ///        positive to trigger into the past or zero to trigger now.
  /// @param clipDurationSeconds The duration of the clip to be generated. The clip can be stopped
  ///        before it is completed by calling StopClip() with the clip ID returned by this function.
  /// @param outFileName The name of the output file to write the clip to.  This must be a valid path
  ///        and filename, and the directory must exist and be writable.  It should end with .h265.
  /// @param callback Optional callback function to be called when the clip is completed or stopped.
  /// @param userData Optional user data to be passed to the callback function.
  /// @param continuous If true, the clip-generation thread will write the clip to disk
  ///        directly rather than buffering it in memory first.  This is required for long
  ///        clips that will not fit in memory.  If false, the clip will be buffered in memory
  ///        first and then written to disk when completed.  This is required when the compress+save
  ///        rate cannot keep up with the frame rate.  NOTE: If there is a continuous clip, then
  ///        no other clips can be operating at the same time because the clip will be using the
  ///        hardware compressor.
  /// @return The ID of the clip that was triggered.  This can be used to identify the clip later.
  //         Zero or a negative return value indicates failure.
  int32_t TriggerClip(float deltaSeconds, float clipDurationSeconds, std::string outFileName,
    ClipCallbackFunction callback = nullptr, void *userData = nullptr, bool continuous = false);

  /// @brief Stop a clip that is currently being generated.
  /// @details This function is not normally used, since clips will complete automatically after their
  /// duration has elapsed. It could be used to handle a situation where there actual duration is not known
  /// in advance, and the clip needs to be stopped based on some external event; in that case a long duration
  /// could be given when triggering the clip, and then it could be stopped when the event occurs.
  /// @param clipId The ID of the clip to stop, as returned by TriggerClip.
  /// @return True if the clip was successfully stopped, false if the clip ID was invalid or the clip was already completed.
  bool StopClip(int32_t clipId);

  /// @brief List of possible image formats that can be returned in a streaming interface.
  enum class ImageFormat {
    NONE = 0, ///< No image format specified.
    RGB8,     ///< RGB format, with 3 bytes per pixel (R, G, B).
    BGR8,     ///< BGR format, with 3 bytes per pixel (B, G, R).
    YUV_NV12  ///< YUV format with NV12 layout, with 1.5 bytes per pixel (Y plane followed by interleaved UV plane).
  };

  /// @brief Structure returned from streaming or single-image interface.
  struct ImageFrame {
    std::shared_ptr<uint8_t> buffer;                  ///< Shared pointer (CPU or CUDA, depending on the request) to start of image data
    std::chrono::steady_clock::time_point timestamp;  ///< Timestamp of when the frame was captured
    uint32_t width;                                   ///< Width of the image frame in pixels
    uint32_t stride;                                  ///< Stride of the image data (number of bytes per row)
    uint32_t height;                                  ///< Height of the image frame in pixels
    ImageFormat format;                               ///< Format of the image data (e.g., RGB, BGR, YUV_NV12)
  };

  /// @brief Get the most-recent image buffer from the camera source.
  /// @details This function returns the most recent image buffer captured from the camera source.
  /// If no frames are available (if called immediately after construction and before any frames have
  /// been captured), it returns nullptr. This can be called whether or not clips are being generated.
  /// @param format The format of the image buffer to return. This can be RGB8, BGR8, or YUV_NV12.
  /// @param useGPUBuffers If true, the returned image buffer will be allocated in GPU memory and the
  ///        shared pointer will be a shared pointer to GPU memory. If false, the image buffer will
  ///        be allocated in CPU memory.  The default is false.  Note that if true, the caller must be
  ///        able to handle a shared pointer to GPU memory and the image processing pipeline must be
  ///        able to handle it as well.
  /// @return A shared pointer to the most recent image buffer, or nullptr if no frames are available.
  ImageFrame GetMostRecentImage(ImageFormat format = ImageFormat::RGB8, bool useGPUBuffers = false);

  /// @brief Streaming interface returned when a stream is created.
  /// @details This is a virtual base class for the type that handles the streamin, describing its interface.
  class ImageStream {
  public:
    /// @brief Virtual base class ensures that the proper destructor is called for a pointer to a derived class.
    virtual ~ImageStream() = default;

  protected:
    /// @brief Constructor. This is protected to prevent direct instantiation of the base class.
    ImageStream() = default;
  };

  /// @brief Stream-description parameters to pass in when creating a stream.
  struct StreamDescription {
    /// Width of the image frames to be returned in the stream, in pixels.  Zero matches the camera source width.
    /// If this is larger than the camera source width, the edges will not be filled in and the height
    /// will crop as needed.
    /// If both width and height are the same size or smaller than the camera source, the best-fit
    /// rectangle with the same aspect ratio as the camera will be used, potentially cropping some of the
    /// camera image.
    /// This must be an even number.
    uint32_t width = 0;

    /// Height of the image frames to be returned in the stream, in pixels.  Zero matches the camera source height.
    /// If this is larger than the camera source height, the edges will not be filled in and the
    /// width will crop as needed.
    /// If both width and height are the same size or smaller than the camera source, the best-fit
    /// rectangle with the same aspect ratio as the camera will be used, potentially cropping some of the
    /// camera image.
    /// This must be an even number.
    uint32_t height = 0;

    /// Number of frames per second to capture from the camera source and put in the stream.
    /// Zero matches the camera source frames per second.  A postive value will be used to compute an
    /// integer subsampling of the actual camera frame rate that is as close as possible to the requested
    /// frame rate without going under.  For example, if the camera source is 240 fps and the requested frame
    /// rate is 50 fps, then frames will be captured at 60 fps (every 4th frame) since that is the closest to
    /// 50 fps without going under. A negative value is invalid.
    float framesPerSecond = 0.0f;

    /// Format of the image buffers to be returned in the stream (e.g., RGB, BGR, YUV_NV12).
    ImageFormat format = ImageFormat::YUV_NV12;

    /// Approach to use when down-sampling the image if the requested size is smaller than the camera source size in a dimension.
    BA10_Resampler::ResamplingApproach resamplingApproach = BA10_Resampler::ResamplingApproach::NEAREST;
  };

  /// @brief Create a streaming interface to get image buffers from the camera source as they are captured.
  /// @details This function creates a streaming interface that allows the caller to receive image buffers
  /// from the camera source as they are captured.
  /// The image buffers are returned in a thread-safe queue provided by the caller.
  /// The caller can read from this queue to get the most recent image buffers, which will be in the format
  /// specified by the caller. The streaming thread will continue to capture frames and put them in the queue
  /// until the ImageStream object is destroyed.
  /// @param sd A StreamDescription structure that specifies the parameters for the stream.
  /// @param outputQueue A shared pointer to a thread-safe queue provided by the caller, where the image buffers will
  ///        be put as they are captured. The caller can read from this queue to get the most recent image buffers.
  /// @param useGPUBuffers If true, the image buffers put in the output queue will be allocated in GPU memory and
  ///        the shared pointer will be a shared pointer to GPU memory. If false, the image buffers will be allocated
  ///        in CPU memory.  The default is false.  Note that if true, the caller must be able to handle shared pointers
  ///        to GPU memory and the image processing pipeline must be able to handle them as well.
  /// @return A shared pointer to the ImageStream object that was created. The caller should keep this object alive
  ///        as long as they want to receive image buffers from the stream. When this object is destroyed, the streaming
  ///        thread will stop.  A nullptr return value indicates failure to create the stream (e.g., invalid parameter).
  std::shared_ptr<ImageStream> CreateImageStream(StreamDescription sd,
    std::shared_ptr< acl::TSQueue<ImageFrame> > outputQueue, bool useGPUBuffers = false);

  /// @brief Destructor.
  virtual ~Clipper();

protected:
  Clipper() = delete;
  std::string m_cameraDevice; ///< Camera device to capture frames from (e.g., /dev/video0).
  float m_pastBufferSeconds; ///< Number of seconds of past frames to keep in the buffer.
  float m_framesPerSecond; ///< Frames per second to capture from the camera source.
  int m_verbosity; ///< Verbosity level for logging.
  std::array<float, 9> m_colorCorrectionMatrix; ///< Color correction matrix to apply to the frames.
  std::array<float, 9> m_whiteBalanceGains; ///< White balance gains to apply to the frames after color correction.
  std::array<float, 9> m_YUVMatrix; ///< YUV conversion matrix to use when writing clips.

  uint32_t m_width; ///< Width of the frames captured from the camera source.
  uint32_t m_height; ///< Height of the frames captured from the camera source.
  size_t m_frameSize; ///< Size of each frame in bytes (width * height * sizeof(uint16_t).
  bool m_rotate180; ///< Whether to rotate the image 180 degrees during conversion.

  std::string m_constructorStatus; ///< Status from the constructor, empty if okay.
  uint32_t m_lastClipId; ///< The last clip ID that has been assigned.

  /// @brief Element that is stored in the image buffer queue.
  struct TimedImageBuffer {
    std::chrono::steady_clock::time_point timestamp; ///< Timestamp of the image buffer
    std::shared_ptr<uint16_t> buffer; ///< Shared pointer to the image buffer
  };

  //======================================================================
  // Objects related to thread-safe access to the image buffer list and filling it.

  std::mutex m_imageQueueMutex; ///< Mutex for synchronizing access to the image queue
  std::list<TimedImageBuffer> m_imageQueue; ///< Queue of image buffers with timestamps
  ///< Size of the image queue based on past buffer seconds and frames per second
  size_t m_imageQueueMaxSize;

  /// Thread to read frames from the camera source and write them into the buffer list.
  std::thread m_readThread;
  void ReadThreadFunction();
  std::atomic<bool> m_readThreadQuit; ///< Flag to indicate if the read thread should stop.

  //======================================================================
  // Objects related to clip generation and management.

  /// @brief Structure that holds information about a clip being written to disk.
  struct ClipInfo {
    uint32_t clipId;                ///< ID of the clip being written.
    std::string fileName;           ///< Output file name
    float deltaSeconds;             ///< Seconds of past frames to include in the clip (positive or zero)
    float duration;                 ///< The intended and then actual duration of the clip
    ClipCallbackFunction callback;  ///< Callback function to call when completed or cancelled, nullptr if none
    void* userData;                 ///< Data to pass to callback function, if it is called
    bool continuous;                ///< Whether the clip is continuous (true) or stored (false)
  };

  /// @brief Information about the clips that have active threads running.
  struct ActiveClipInfo {
    ClipInfo clip;                        ///< Information about the clip being triggered
    std::shared_ptr<std::thread> thread;  ///< Thread that is generating the clip
    std::atomic<bool> done;               ///< Flag to indicate if the clip thread is done
  };
  void ClipThreadFunction(ActiveClipInfo& clipInfo);
  std::mutex m_activeClipMutex; ///< Mutex to synchronize access to the active clip list
  std::list< std::shared_ptr<ActiveClipInfo> > m_activeClips; ///< List of clips threads that are active

  /// Thread to join active threads when they are done.
  std::thread m_activeClipReaper;
  void ActiveClipReaperFunction();
  std::atomic<bool> m_activeClipReaperQuit;  ///< Notifies the reaper that it should exit

  //======================================================================
  // Objects related to writing clips to disk.

  /// @brief Structure that holds information to be sent to the writing thread
  struct WriteClipInfo {
    ClipInfo clip;                          ///< Information about the clip being written
    acl::TSQueue< std::shared_ptr<uint16_t> > buffers;  ///< Queue of image buffers to write
    std::atomic_bool done;                  ///< Flag to indicate if the buffer-filling is done
  };
  acl::TSQueue< std::shared_ptr<WriteClipInfo> > m_writeQueue; ///< Thread-safe queue for write entries
  /// Threads to write frames, compressing on the way
  std::thread m_writeThread;
  std::atomic<bool> m_writeThreadQuit;  ///< Set to true to make WriteThreadFunction quit.
  void WriteThreadFunction(); ///< Watch the queue and call the functon to write the frames.
  bool ConvertCompressWrite(WriteClipInfo& info);  ///< Non-threaded function to convert, compress, and write the frames.

  // Private class to enable us to hide #includes from the public interface.
  class Clipper_Private;
  std::shared_ptr<Clipper_Private> m_private; ///< Pointer to the private implementation class.

  friend std::string Clipper_Test();
  friend class ImageStream_Private;
};

/// @brief Test function to verify all conversion classes.
/// @return Empty string if successful, or an error message if not.
std::string Clipper_Test();
