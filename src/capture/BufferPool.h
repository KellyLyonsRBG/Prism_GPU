// Copyright (c) 2025-2026 Transformative Optics Corporation. All rights reserved.

/// @file
/// A set of classes that implement a pool of 16-bit mono image buffers.
/// This pool may be pre-allocated and maintains an "unused" pool
/// of freed buffers.  The buffers themselves know to return themselves
/// to the pool when they are deleted.  Operation is thread safe.
///
/// @section LICENSE
/// Copyright Aqueti, 2016
///
/// @author Russ Taylor working through ReliaSolve for Aqueti
///

#pragma once

#include <cstdint>
#include <list>
#include <mutex>
#include <memory>
#include <string>

/// @brief Class that manages a pool of buffers, including an unused pool.
///
/// Thread-safe allocation and deallocation of image buffers, including
/// allocation of the buffers and maintenance of an unused pool of buffers
/// that avoids the need to perform buffer allocations as buffers are
/// freed and then needed again.

class ImageBuffer_allocator {
public:
  /// @brief Describe the size of the image and how many to preallocate.
  ImageBuffer_allocator(
    int width,              ///< Width of the image buffers this class allocates
    int height,             ///< Height of the image buffers this class allocates
    size_t preallocate = 0  ///< How many buffers to preallocate on the unused list
  );

  /// @brief Destroys all unused textures.
  virtual ~ImageBuffer_allocator();

  /// @brief Returns an image buffers to use, allocating if no unused ones found.
  ///
  /// The client just needs to delete the returned buffer and it will
  /// re-insert itself onto the unused list.
  /// @return nullptr on failure, pointer to texture buffer on success.
  std::shared_ptr<uint16_t> get_buffer();

  /// @brief Tests this class to ensure that it is operating as expected.
  /// @return Empty string on success and message indicating failure mode on failure.
  static std::string test();

protected:
  int m_width;      ///< Width of the image buffers we create.
  int m_height;     ///< Height of the image buffers we create
  size_t m_imagesPerBlock; ///< Number of images to allocate at once when we need to allocate more.

  /// Private class to hide implementation details and #includes from the public interface.
  class Private;
  std::shared_ptr<Private> m_private; ///< Pointer to the private implementation class.

  /// List of unused but pre-allocated buffers and mutex for synchronizing access to it.
  std::shared_ptr< std::list<uint16_t*> > m_unused;
  std::shared_ptr<std::mutex> m_mutex;

  /// @brief Allocate a batch of image buffers and add them to the m_unused queue.
  /// @param count The number of buffers to allocate in this batch.
  /// @return True on success, false on failure.
  bool allocate_buffer_batch(size_t count);
};
