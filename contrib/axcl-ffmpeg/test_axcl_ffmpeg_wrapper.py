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


if __name__ == "__main__":
    unittest.main()
