# Prism_GPU Design

Date: 2026-06-10

## Goal

Create a new `Prism_GPU` repository that replaces Prism's GStreamer capture, stitching, and encoding path with a GPU-first pipeline based on FieldCam's `Clipper` concept and the `TMAVideoEncoder` library. The output is one stitched encoded video stream from four sensors.

## Context

The current `Prism` application is a small C++ program that builds a GStreamer pipeline string:

```text
source x4 -> nvcompositor/parallax -> nvvidconv -> nvv4l2h265enc -> sink
```

This is useful for fast integration, but it makes capture, frame synchronization, stitching, and encoding depend on GStreamer behavior. FieldCam already has a lower-level path:

- `Clipper` captures from V4L2 devices and keeps a rolling frame buffer.
- `Clipper::CreateImageStream()` exposes live frames.
- `Clipper::ConvertCompressWrite()` uses `TMAEncode::TMAEncoder` directly for H.265/H.264 encoding.
- `TMAVideoEncoder` is actively developed and should remain an upstream dependency.

`Prism_GPU` should preserve Prism's focused configuration/application shape while reusing the FieldCam capture and encoder work.

## Architecture

The primary runtime path is:

```text
Clipper cam0 \
Clipper cam1  -> FrameSynchronizer -> CudaStitcher -> TmaEncoderAdapter -> EncodedOutput
Clipper cam2 /
Clipper cam3
```

### GpuCameraArray

`GpuCameraArray` owns the four sensor pipelines and the main processing lifecycle. It is the replacement for Prism's GStreamer-backed `CameraArray`.

Responsibilities:

- Load sensor configuration.
- Construct one `Clipper` per sensor.
- Start and stop all capture resources.
- Drive the processing loop.
- Surface fatal capture, stitch, and encode errors.
- Preserve Prism's focus-control model where the hardware supports it.

### FrameSynchronizer

`FrameSynchronizer` consumes live image streams from all four clippers and emits one frame set at a time.

The first implementation should use a simple latest-complete-set policy:

- Keep the newest frame from each sensor.
- Emit a set once all four sensors have at least one frame.
- Drop stale frames rather than building unbounded queues.

A later implementation can add timestamp tolerance and frame-set diagnostics once real hardware timing behavior is measured.

### CudaStitcher

`CudaStitcher` accepts one four-camera frame set and writes a single stitched NV12 output frame suitable for `TMAEncoder`.

The first milestone should implement deterministic tile composition. This gives a debuggable output and validates the end-to-end GPU/encoder path before the final panoramic/parallax stitcher is ready.

The stitcher interface should not expose tile-specific behavior to the rest of the application. Future work can replace the implementation with calibration-driven panoramic or parallax stitching without changing capture or encoding.

### TmaEncoderAdapter

`TmaEncoderAdapter` is the only `Prism_GPU` component that directly uses `TMAEncode::TMAEncoder`.

Responsibilities:

- Own `TMAEncode::TMAEncoder`.
- Request encoder input buffers.
- Map CUDA planes.
- Hand stitched NV12 frames to the encoder.
- Drain encoded output buffers.
- Flush and close the stream cleanly on shutdown.
- Translate encoder exceptions into Prism_GPU status/errors.

This adapter isolates `Prism_GPU` from API churn while `TMAVideoEncoder` is actively developed.

### EncodedOutput

The first output target should be a raw H.265 elementary stream file. This keeps the first milestone independent of container muxing.

MP4 or fragmented stream output can be added as an explicit output backend after the first H.265 stream is validated.

## Dependency Strategy

`TMAVideoEncoder` must not be copied into `Prism_GPU`.

Use a git submodule:

```text
dependencies/TMAVideoEncoder
```

The submodule should track upstream `main` during development so new encoder work can be incorporated quickly.

Guardrails:

- The README documents how to update the submodule from `main`.
- Startup logs include the checked-out `TMAVideoEncoder` SHA.
- Deployment metadata records both the `Prism_GPU` SHA and the `TMAVideoEncoder` SHA.
- Encoder fixes are made upstream in `TMAVideoEncoder`, then consumed by updating the submodule.
- Build or smoke-test failures after a submodule update are treated as integration failures in the adapter layer unless the upstream encoder contract changed.

FieldCam `Clipper` code should initially be reused with minimal changes. If reuse becomes awkward because of FieldCam-specific assumptions, extract only the capture/conversion pieces required by `Prism_GPU` into clearly named local libraries and keep encoder code upstream.

## Configuration

The initial config should be JSON and close to Prism's existing style:

```json
{
  "encoder": {
    "codec": "H265",
    "output": "/tmp/prism_gpu.h265",
    "width": 3840,
    "height": 2160
  },
  "sensors": [
    { "name": "cam_00", "device": "/dev/video0", "width": 1920, "height": 960, "fps": 240 },
    { "name": "cam_01", "device": "/dev/video1", "width": 1920, "height": 960, "fps": 240 },
    { "name": "cam_02", "device": "/dev/video2", "width": 1920, "height": 960, "fps": 240 },
    { "name": "cam_03", "device": "/dev/video3", "width": 1920, "height": 960, "fps": 240 }
  ]
}
```

The first config should avoid unused production fields. Add focus, calibration, timestamp policy, bitrate, and container fields when the implementation needs them.

## Error Handling

Startup should fail fast if:

- The config is invalid.
- Any required sensor is missing.
- A `Clipper` cannot initialize.
- The stitch output dimensions are invalid.
- `TMAEncoder` cannot be constructed.
- The output file cannot be opened.

During runtime:

- Capture failure from any required sensor stops the stitched stream.
- Encoder exceptions stop the stream and flush logs.
- Synchronizer starvation should log which sensor is missing frames.
- Shutdown should flush the encoder before exiting when possible.

## Testing And Verification

Local verification should include:

- Config parsing tests.
- Synchronizer tests with synthetic timestamps and dropped frames.
- Stitcher tile-layout tests using synthetic frame IDs or color bars.
- Encoder adapter smoke test on Jetson hardware.
- End-to-end run that creates one H.265 output and logs both repo SHAs.

Hardware verification should confirm:

- Four clippers start concurrently.
- Output resolution matches config.
- Encoded stream duration matches runtime.
- Frame rate is stable enough for the intended use.
- `TMAVideoEncoder` updates from `main` are visible in logged SHA metadata.

## First Milestone

1. Create the `Prism_GPU` repository.
2. Add `TMAVideoEncoder` as a submodule tracking `main`.
3. Bring in the FieldCam `Clipper` dependencies needed for V4L2 capture and BA10 conversion.
4. Implement `GpuCameraArray`, `FrameSynchronizer`, tile-mode `CudaStitcher`, `TmaEncoderAdapter`, and file output.
5. Produce one H.265 file from four sensors.
6. Log exact `Prism_GPU` and `TMAVideoEncoder` SHAs at startup.
7. Verify on Jetson hardware with a short capture.

## Deferred Work

- Calibration-driven panoramic/parallax stitching.
- Timestamp tolerance policy based on measured sensor behavior.
- MP4 or fragmented container output.
- Live network streaming.
- More advanced encoder controls such as bitrate, profile, level, GOP, and SPS/PPS policy.
- Packaging and deployment service integration.

