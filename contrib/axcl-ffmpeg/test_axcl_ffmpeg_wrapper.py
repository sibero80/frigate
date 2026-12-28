"""Unit tests for the experimental AXCL FFmpeg wrapper."""

import importlib.util
import os
import unittest
from unittest.mock import patch

_WRAPPER_PATH = os.path.join(os.path.dirname(__file__), "axcl-ffmpeg-wrapper.py")
_SPEC = importlib.util.spec_from_file_location("axcl_ffmpeg_wrapper", _WRAPPER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
wrapper = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wrapper)


class TestAxclFfmpegWrapper(unittest.TestCase):
    def test_needs_system_ffmpeg_detects_vaapi_and_x264(self):
        with patch("os.path.exists", return_value=True):
            self.assertTrue(
                wrapper._needs_system_ffmpeg(["-hwaccel", "vaapi", "-i", "rtsp://x"])
            )
            self.assertTrue(
                wrapper._needs_system_ffmpeg(["-c:v", "libx264", "out.mp4"])
            )
            self.assertTrue(
                wrapper._needs_system_ffmpeg(["-vf", "scale_vaapi=w=640:h=360"])
            )
            self.assertFalse(
                wrapper._needs_system_ffmpeg(
                    [
                        "-c:v",
                        "h264_axdec",
                        "-fmt",
                        "yuv420p",
                        "-i",
                        "rtsp://127.0.0.1:8554/cam",
                    ]
                )
            )

    def test_find_axdec_rtsp_matches_single_detect_stream_only(self):
        args = [
            "-c:v",
            "h264_axdec",
            "-fmt",
            "yuv420p",
            "-rtsp_transport",
            "tcp",
            "-i",
            "rtsp://127.0.0.1:8554/cam_detect",
            "-f",
            "rawvideo",
            "pipe:",
        ]
        self.assertEqual(wrapper._find_axdec_rtsp(args), ("h264_axdec", 6))

        # Audio encode or non-axdec record-only command must pass through
        self.assertEqual(wrapper._find_axdec_rtsp(args + ["-c:a", "aac"]), (None, None))
        self.assertEqual(
            wrapper._find_axdec_rtsp(
                ["-i", "rtsp://127.0.0.1:8554/cam", "-c", "copy", "a.mp4"]
            ),
            (None, None),
        )

    def test_make_axcl_env_prepends_ffmpeg_libs(self):
        with patch.dict(os.environ, {"LD_LIBRARY_PATH": "/existing/lib"}, clear=False):
            env = wrapper._make_axcl_env()
        self.assertTrue(
            env["LD_LIBRARY_PATH"].startswith("/usr/lib/axcl/ffmpeg:/usr/lib/axcl:")
        )

    def test_build_pipeline_cmds_h264_with_level_and_pipe_isolation(self):
        args = [
            "-hide_banner",
            "-loglevel",
            "warning",
            "-c:v",
            "h264_axdec",
            "-fmt",
            "yuv420p",
            "-ax_h264_level",
            "3.1",
            "-rtsp_transport",
            "tcp",
            "-timeout",
            "10000000",
            "-i",
            "rtsp://127.0.0.1:8554/cam_sub",
            "-r",
            "5",
            "-f",
            "rawvideo",
            "pipe:",
        ]
        codec, rtsp_idx = wrapper._find_axdec_rtsp(args)
        self.assertEqual((codec, rtsp_idx), ("h264_axdec", 13))
        feeder, decoder = wrapper._build_pipeline_cmds(
            args, codec, rtsp_idx, video_fd=7
        )
        self.assertIn("h264_metadata=level=3.1,dump_extra=freq=keyframe", feeder)
        self.assertIn("-f", feeder)
        self.assertEqual(feeder[feeder.index("-f") + 1], "h264")
        self.assertNotIn("-ax_h264_level", decoder)
        self.assertIn("-use_wallclock_as_timestamps", decoder)
        self.assertEqual(decoder[-1], "pipe:7")

    def test_build_pipeline_cmds_hevc_axdec_default_and_level(self):
        args = [
            "-c:v",
            "hevc_axdec",
            "-fmt",
            "yuv420p",
            "-rtsp_transport",
            "tcp",
            "-i",
            "rtsp://127.0.0.1:8554/cam_hevc",
            "-f",
            "rawvideo",
            "pipe:",
        ]
        codec, rtsp_idx = wrapper._find_axdec_rtsp(args)
        self.assertEqual((codec, rtsp_idx), ("hevc_axdec", 6))
        feeder, decoder = wrapper._build_pipeline_cmds(
            args, codec, rtsp_idx, video_fd=5
        )
        self.assertIn("dump_extra=freq=keyframe", feeder)
        self.assertEqual(feeder[feeder.index("-f") + 1], "hevc")
        self.assertEqual(decoder[decoder.index("-f") + 1], "hevc")
        self.assertEqual(decoder[-1], "pipe:5")

        args_lvl = [
            "-c:v",
            "hevc_axdec",
            "-ax_hevc_level",
            "4.1",
            "-rtsp_transport",
            "tcp",
            "-i",
            "rtsp://127.0.0.1:8554/cam_hevc",
            "-f",
            "rawvideo",
            "pipe:",
        ]
        codec2, rtsp_idx2 = wrapper._find_axdec_rtsp(args_lvl)
        feeder2, decoder2 = wrapper._build_pipeline_cmds(
            args_lvl, codec2, rtsp_idx2, video_fd=6
        )
        self.assertIn("hevc_metadata=level=4.1,dump_extra=freq=keyframe", feeder2)
        self.assertNotIn("-ax_hevc_level", decoder2)
        self.assertEqual(decoder2[-1], "pipe:6")


if __name__ == "__main__":
    unittest.main()
