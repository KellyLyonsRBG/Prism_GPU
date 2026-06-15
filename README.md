# Prism_GPU

Standalone GPU-first four-camera stitching and encoding pipeline.

`Prism_GPU` replaces Prism's GStreamer video path with:

```text
Clipper cam0 \
Clipper cam1  -> FrameSynchronizer -> CudaStitcher -> TmaEncoderAdapter -> one H.265 output
Clipper cam2 /
Clipper cam3
```

The first milestone is a simple 2x2 stitched/tiled output encoded through `TMAVideoEncoder`. The stitcher interface is intentionally separate so calibration-driven panoramic stitching can replace tile mode later.

## Dependency Strategy

`TMAVideoEncoder` is a live upstream dependency and should be added as a git submodule tracking `main`:

```bash
git submodule add -b main git@github.com:transformative-optics-corporation/TMAVideoEncoder.git dependencies/TMAVideoEncoder
git submodule update --remote dependencies/TMAVideoEncoder
```

The application must log both the `Prism_GPU` git SHA and the checked-out `TMAVideoEncoder` SHA at startup.

## Current State

This repository currently contains design docs, the `TMAVideoEncoder` submodule,
and a minimal Clipper-based capture/conversion implementation under
`src/capture`.

Implementation should follow:

- [Design Spec](docs/superpowers/specs/2026-06-10-prism-gpu-design.md)
- [Implementation Plan](docs/superpowers/plans/2026-06-10-prism-gpu.md)
