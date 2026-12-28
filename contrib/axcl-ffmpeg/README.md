# Experimental AXCL FFmpeg Wrapper for AXERA AX650N / AX8850N (`h264_axdec`)

This companion wrapper enables hardware H.264/HEVC video decoding (`h264_axdec` / `hevc_axdec`) on AXERA AX650N / AX8850N PCIe cards (such as the Radxa AICore AX-M1) using the FFmpeg 7.1 binary shipped in Radxa's `AXCL 3.6.5` host package (`/usr/bin/axcl/ffmpeg/ffmpeg`).

## Why this is a companion wrapper (not a core `ffmpeg_presets.py` PR yet)

Testing against Radxa's closed-source `AXCL 3.6.5` FFmpeg build revealed three upstream-blocking defects that require a wrapper around the vendor binary:

1. **Mid-GOP RTSP aborts (`AX_ERR_VDEC_STRM_ERROR`):** Calling `ffmpeg -c:v h264_axdec -i rtsp://...` directly fails ~80% of stream joins with `AX_ERR_VDEC_STRM_ERROR` / `BUF_EMPTY`, followed by `Assertion consumed != -11 at libavcodec/decode.c:471` (`SIGABRT`). Feeding an Annex-B pipe with `-bsf:v dump_extra=freq=keyframe` guarantees `[SPS][PPS][IDR]` on packet 0 and resolves the crash completely.
2. **Stdout (`fd 1`) corruption from `libaxcl_rt.so`:** The AXCL runtime prints a ~112-byte `[E][context][axclrtGetCurrentContext][83]: thread N hasn't binded any context yet` log line directly to `fd 1` (`stdout`), which prepends 112 garbage bytes before frame 0 and shifts every Frigate `rawvideo` frame unless `fd 1` is duplicated to a separate inheritable pipe fd (`pipe:<fd>`).
3. **Missing codecs and High-5.1 level sensitivity:** The AXCL FFmpeg build omits VAAPI and `libx264`/`libx265` (needed for previews and fallback cameras), and AX650N VDEC rejects 640x480 H.264 streams advertising SPS Level 5.1 (`0x80080119`) unless the bitstream header is rewritten to Level 3.1 (`-bsf:v h264_metadata=level=3.1`, zero re-encoding).

Once Axera fixes mid-GOP RTSP handling and routes `libaxcl_rt.so` diagnostics to `stderr` instead of `stdout`, a minimal core `preset-axcl-h264` in `frigate/ffmpeg_presets.py` will become clean and maintainable.

## Measured Performance (Intel Celeron J4125 4-core + Radxa AX-M1 8GB)

| Workload | Intel UHD 600 VAAPI | AX-M1 `h264_axdec` (wrapper) |
| --- | ---: | ---: |
| Single 640x360 stream (standalone 15s decode) | 14.5% host CPU | 1.1-1.2% host CPU |
| 12 live cameras (11x 5 fps + 1x 15 fps) + `yolov9-tiny` | load1 6.84 / 62.7% CPU / 14-17% iGPU | load1 1.74 / 33.0% CPU / 0% iGPU |
| 12 live cameras + 2x `yolo26l` 640x640 | load1 10.84 / 82.5% CPU | load1 2.77 / 42.3% CPU / 0% iGPU / 69C |

Zero orphan or zombie `ffmpeg` processes were observed across SIGTERM, SIGPIPE, and SIGKILL teardown tests (`PR_SET_PDEATHSIG(SIGKILL)`).

## Usage

1. Place `axcl-ffmpeg-wrapper.py` at `/opt/axcl-ffmpeg/bin/ffmpeg` (`chmod +x`) and add a small `ffprobe` wrapper at `/opt/axcl-ffmpeg/bin/ffprobe` setting `LD_LIBRARY_PATH=/usr/lib/axcl/ffmpeg:/usr/lib/axcl` before `exec /usr/bin/axcl/ffmpeg/ffprobe "$@"`.
2. Mount `/opt/axcl-ffmpeg:/opt/axcl-ffmpeg:ro` into your Frigate container alongside `/usr/bin/axcl:ro`, `/usr/lib/axcl:ro`, and the AXCL device nodes (`/dev/axcl_host`, `/dev/ax_mmb_dev`, `/dev/msg_userdev`, `/dev/p2p`).
3. Configure Frigate:

```yaml
ffmpeg:
  path: /opt/axcl-ffmpeg
  hwaccel_args:
    - -c:v
    - h264_axdec
    - -fmt
    - yuv420p
```

For cameras whose H.264 substream advertises High Level 5.1 on a sub-720p resolution, add `-ax_h264_level "3.1"` to that camera's `ffmpeg.hwaccel_args`. For HEVC cameras, set `-c:v hevc_axdec` (and optionally `-ax_hevc_level "4.1"` if a camera advertises an oversized SPS level). Keep `detect` and `record` on separate camera `ffmpeg.inputs` entries so `record` runs pure `-c copy` without passing `-c:a` alongside `h264_axdec`/`hevc_axdec`.

## Upstream AXCL Bugs Tracked

Two closed-source vendor bugs in `AXCL 3.6.5` (also reproduced in `AXCL 3.10.2`) currently prevent a direct upstream `preset-axcl-h264` in Frigate without this wrapper:

1. **`libaxcl_rt.so` writes diagnostics to `stdout` (`fd 1`):** On first decode call from a worker thread, `libaxcl_rt.so` prints `[E][context][axclrtGetCurrentContext][83]: thread <tid> hasn't binded any context yet` to `fd 1` instead of `fd 2`, corrupting piped binary streams (such as FFmpeg `rawvideo` `pipe:`) by ~112 bytes.
2. **`h264_axdec` aborts on mid-GOP RTSP joins and rejects sub-720p High-5.1 SPS headers:** Feeding live RTSP packets starting on a non-IDR frame returns `AX_ERR_VDEC_STRM_ERROR` (`-EAGAIN`) from the legacy decode callback, triggering `Assertion consumed != (-(11)) failed at libavcodec/decode.c:471` (`SIGABRT`). Additionally, 640x480 streams declaring H.264 Level 5.1 fail with `vdec_sendstream failed ret:0x80080119` until the SPS level header is rewritten to `3.1`.
