// Copyright (c) 2025-2026 Transformative Optics Corporation. All rights reserved.

/// A set of classes that implement a pool of 16-bit monochrome image buffers.
/// This pool may be pre-allocated and maintains an "unused" pool
/// of freed buffers.  The buffers themselves know to return themselves
/// to the pool when they are deleted.  Operation is thread safe.
///
/// @section LICENSE
/// Copyright Aqueti, 2016
///
/// @author Russ Taylor working through ReliaSolve for Aqueti
///

#include "BufferPool.h"
#include <vector>
#include <cuda_runtime.h>

/// Private class to persist after the public class is destroyed so that buffers remain alive until all references
/// to them are gone.  The parent class captures a shared pointer to this class in its lambda functions when creating
/// shared_ptr deleters so that the buffers will remain alive until all references to them are gone, even if the
/// parent class is destroyed.
class ImageBuffer_allocator::Private {
public:
  /// @brief Allocate a pointer to a block of images and return a pointer to its beginning.
  /// @param width Width of the image buffers to allocate.
  /// @param height Height of the image buffers to allocate.
  /// @param blocks Number of blocks to allocate.
  /// @return The pointer to the beginning of the allocated block on success, nullptr on failure.
  ///         The shared_ptr destructor will call cudaFree on the memory when it is no longer in use.
  uint16_t* Allocate(size_t width, size_t height, size_t blocks)
  {
    uint16_t* bufPtr = nullptr;
    auto ret = cudaMalloc(&bufPtr, width * height * blocks * sizeof(uint16_t));
    if (ret != cudaSuccess) {
      return nullptr;
    }

    // Add the pointer to the list of buffers that we have allocated so that we can free it when we are destroyed.
    m_buffers.push_back(std::shared_ptr<uint16_t>(bufPtr, [](uint16_t* ptr) {
      cudaFree(ptr);
      }));
    return bufPtr;
  }

  /// List of buffers that we have allocated.
  /// The buffers are shared pointers to a block of memory allocated with cudaMalloc, and the shared pointer
  /// destructor will call cudaFree on the memory when we are destroyed.
  std::list< std::shared_ptr<uint16_t> > m_buffers;
};

ImageBuffer_allocator::ImageBuffer_allocator(
  int width, int height, size_t preallocate)
  : m_width(width)
  , m_height(height)
  , m_imagesPerBlock(200)
  , m_private(std::make_shared<Private>())
  , m_unused(std::make_shared< std::list<uint16_t*> >())
  , m_mutex(std::make_shared<std::mutex>())
{
  // Pre-allocate a single batch of buffers unless we've been asked to allocate more than that.
  if (!allocate_buffer_batch(std::max(m_imagesPerBlock, preallocate))) {
    throw std::runtime_error("ImageBuffer_allocator::ImageBuffer_allocator(): Failed to preallocate buffers");
  }
}

ImageBuffer_allocator::~ImageBuffer_allocator()
{
  // The m_private shared_ptr will automatically clean up all of the buffers that we have allocated when it is
  // destroyed, which may happen now or after the last shared_ptr we've handed out via get_buffer() is destroyed, whichever comes last.
}

bool ImageBuffer_allocator::allocate_buffer_batch(size_t count)
{
  uint16_t* bufPtr = m_private->Allocate(m_width, m_height, count);
  if (bufPtr == nullptr) {
    return false;
  }
  // Add the buffers to the unused list
  for (size_t j = 0; j < count; j++) {
    m_unused->push_back(bufPtr + j * m_width * m_height);
  }
  return true;
}

std::shared_ptr<uint16_t> ImageBuffer_allocator::get_buffer()
{
  std::lock_guard<std::mutex> lock(*m_mutex);

  // Ensure that we have at least one buffer to return, allocating a batch if needed.
  if (m_unused->size() == 0) {
    if (!allocate_buffer_batch(m_imagesPerBlock)) {
      // Could not allocate a batch, so we return a nullptr.
      return nullptr;
    }
  }

  // Get a buffer from the back of the list and remove it from the list, making a destructor that captures a shared pointer
  // to the private class so that the buffers will remain alive until all references to them are gone, even if the
  // parent class is destroyed.  It also captures shared pointers to the unused list and mutex so that they will
  // persist and we can add the buffers back onto the unused list when they are deleted, even if the parent class is destroyed.
  // The caller is assumed to hold a lock on the mutex for the unused list, so we do not need to lock here.
  std::shared_ptr<Private> privatePtr = m_private;
  std::shared_ptr<std::list<uint16_t*>> unusedPtr = m_unused;
  std::shared_ptr<std::mutex> mutexPtr = m_mutex;
  uint16_t* bufPtr = m_unused->back();
  m_unused->pop_back();
  std::shared_ptr<uint16_t> ret(bufPtr, [privatePtr, unusedPtr, mutexPtr](uint16_t* ptr) {
    std::lock_guard<std::mutex> lock(*mutexPtr);
    unusedPtr->push_back(ptr);
    // The captured privatePtr shared pointer will ensure that the buffers remain alive until all references to
    // them are gone, even if the parent class is destroyed.
  });
  return ret;
}

std::string ImageBuffer_allocator::test()
{
  // Construct an allocator with a requested default number of textures
  // and make sure it gets a batch size of them.
  ImageBuffer_allocator a(32, 32, 10);
  if (a.m_unused->size() != a.m_imagesPerBlock) {
    return "ImageBuffer_allocator::test(): Construction failed";
  }

  // Get a buffer pointer and make sure it is non-null and that the number of unused
  // buffers drops by one.
  std::shared_ptr<uint16_t> b = a.get_buffer();
  if (b == nullptr) {
    return "ImageBuffer_allocator::test(): get_texture failed";
  }
  if (a.m_unused->size() != a.m_imagesPerBlock - 1) {
    return "ImageBuffer_allocator::test(): get_texture size failed";
  }

  // Delete the texture pointer and make sure that the unused count on the
  // allocator goes back to the original.
  b.reset();
  if (a.m_unused->size() != a.m_imagesPerBlock) {
    return "ImageBuffer_allocator::test(): texture delete failed";
  }

  // Get and return the same buffer a number of times and make sure the number
  // of unused buffers stays the same.
  for (size_t i = 0; i < 30; i++) {
    if (nullptr == (b = a.get_buffer())) {
      return "ImageBuffer_allocator::test(): texture churn get failed";
    }
    b.reset();
  }
  if (a.m_unused->size() != a.m_imagesPerBlock) {
    return "ImageBuffer_allocator::test(): texture churn delete failed: "
      + std::to_string(a.m_unused->size());
  }

  // Allocate more buffers than are in a block and make sure the number of allocated
  // buffers goes up by a block size.
  std::vector<std::shared_ptr<uint16_t> > bufs;
  for (size_t i = 0; i < a.m_imagesPerBlock + 1; i++) {
    std::shared_ptr<uint16_t> buf(a.get_buffer());
    bufs.push_back(buf);
  }
  if (bufs.back() == nullptr) {
    return "ImageBuffer_allocator::test(): texture allocate test failed";
  }
  bufs.clear();
  if (a.m_unused->size() != 2 * a.m_imagesPerBlock) {
    return "ImageBuffer_allocator::test(): texture allocate delete failed: expected " +
           std::to_string(2 * a.m_imagesPerBlock) + ", got " +
           std::to_string(a.m_unused->size());
  }

  // Test the case where we destroy the allocator before getting rid of all of
  // the pointers to our objects.  Get a weak pointer to the m_private object
  // so that we can verify that it survives the object deletion but not the
  // buffer-list deletion.
  std::weak_ptr<Private> privatePtr;
  {
    ImageBuffer_allocator b(32, 32, 10);
    if (b.m_unused->size() != b.m_imagesPerBlock) {
      return "ImageBuffer_allocator::test(): Construction failed for second allocator";
    }
    for (size_t i = 0; i < 6; i++) {
      bufs.push_back(b.get_buffer());
    }
    if (bufs.back() == nullptr) {
      return "ImageBuffer_allocator::test(): texture allocate test failed for second allocator";
    }

    privatePtr = b.m_private;
    if (privatePtr.expired()) {
      return "ImageBuffer_allocator::test(): private pointer expired before destruction";
    }
  }
  if (privatePtr.expired()) {
    return "ImageBuffer_allocator::test(): private pointer expired after destruction";
  }
  bufs.clear();
  if (!privatePtr.expired()) {
    return "ImageBuffer_allocator::test(): private pointer did not expire after buffers cleared";
  }

  return "";
}
