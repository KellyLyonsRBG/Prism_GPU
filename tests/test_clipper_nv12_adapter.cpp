#include "adapters/ClipperNv12Adapter.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

static void require(bool value, const char* message)
{
  if (!value) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

int main()
{
  using TriggerClipWithContinuous = int32_t (Clipper::*)(
    float,
    float,
    std::string,
    ClipCallbackFunction,
    void*,
    bool);
  static_assert(std::is_same_v<decltype(static_cast<TriggerClipWithContinuous>(&Clipper::TriggerClip)),
                               TriggerClipWithContinuous>);

  constexpr int width = 8;
  constexpr int height = 4;
  auto storage = std::make_shared<std::vector<std::uint8_t>>(width * height * 3 / 2);

  Clipper::ImageFrame source;
  source.buffer = std::shared_ptr<std::uint8_t>(storage, storage->data());
  source.width = width;
  source.height = height;
  source.stride = width;
  source.format = Clipper::ImageFormat::YUV_NV12;
  source.timestamp = std::chrono::steady_clock::time_point(std::chrono::nanoseconds(9876));

  Parallax::Nv12FrameView view;
  require(PrismGpu::Adapters::tryMakeNv12FrameView(source, 3, view), "NV12 Clipper frame should adapt");
  require(view.y.data == storage->data(), "adapter should not copy the Y plane");
  require(view.uv.data == storage->data() + width * height, "adapter should locate the contiguous UV plane");
  require(view.camera_id == 3, "adapter should preserve the provided camera id");
  require(view.timestamp_ns == 9876, "adapter should convert the timestamp to nanoseconds");

  source.format = Clipper::ImageFormat::RGB8;
  require(!PrismGpu::Adapters::tryMakeNv12FrameView(source, 3, view), "RGB Clipper frame should not adapt as NV12");
}
