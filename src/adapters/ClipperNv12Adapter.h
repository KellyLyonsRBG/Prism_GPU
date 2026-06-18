#pragma once

#include "Nv12FrameView.h"
#include "Clipper.h"

#include <chrono>
#include <cstdint>

namespace PrismGpu::Adapters {

inline bool tryMakeNv12FrameView(
  const Clipper::ImageFrame& source,
  int camera_id,
  Parallax::Nv12FrameView& output)
{
  if (source.format != Clipper::ImageFormat::YUV_NV12 || !source.buffer) {
    return false;
  }

  const auto timestamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
    source.timestamp.time_since_epoch());

  Parallax::Nv12FrameView view;
  view.y = {source.buffer.get(), static_cast<int>(source.stride)};
  view.uv = {
    source.buffer.get() + source.stride * source.height,
    static_cast<int>(source.stride)
  };
  view.width = static_cast<int>(source.width);
  view.height = static_cast<int>(source.height);
  view.camera_id = camera_id;
  view.timestamp_ns = static_cast<std::uint64_t>(timestamp.count());

  if (!Parallax::isValidNv12Frame(view)) {
    return false;
  }

  output = view;
  return true;
}

} // namespace PrismGpu::Adapters
