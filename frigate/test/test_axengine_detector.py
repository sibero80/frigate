"""Offline unit tests for the AXEngine NPU detector plugin.

The axengine runtime module is mocked via sys.modules so all preset resolution,
local .axmodel path loading, output layout auto-detection, and multi-head YOLO
decoders (single-output YOLOv9, 6-output YOLO26, 3-output DFL YOLO11, 6-output
DFL YOLOv8) run without AXERA hardware.
"""

import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from frigate.detectors.detector_config import (
    InputDTypeEnum,
    InputTensorEnum,
    ModelConfig,
    ModelTypeEnum,
    PixelFormatEnum,
)
from frigate.detectors.plugins import axengine as ax_mod


class _FakeMeta:
    def __init__(self, name: str, shape: list[int], dtype: str = "float32"):
        self.name = name
        self.shape = shape
        self.dtype = dtype


class _FakeSession:
    def __init__(
        self,
        model_path: str,
        inputs: list[_FakeMeta],
        outputs: list[_FakeMeta],
        run_outputs: list[np.ndarray],
        provider_options=None,
    ):
        self.model_path = model_path
        self._inputs = inputs
        self._outputs = outputs
        self._run_outputs = run_outputs
        self.provider_options = provider_options
        self.last_feeds: dict[str, np.ndarray] | None = None

    def get_inputs(self) -> list[_FakeMeta]:
        return self._inputs

    def get_outputs(self) -> list[_FakeMeta]:
        return self._outputs

    def run(self, _output_names, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.last_feeds = feeds
        return self._run_outputs


def _make_config(
    model_path: str,
    labelmap_path: str,
    width: int = 640,
    height: int = 640,
    model_type: ModelTypeEnum = ModelTypeEnum.yologeneric,
    pixel_format: PixelFormatEnum = PixelFormatEnum.rgb,
    input_tensor: InputTensorEnum = InputTensorEnum.nhwc,
    input_dtype: InputDTypeEnum = InputDTypeEnum.int,
    device: int | None = None,
) -> ax_mod.AxengineDetectorConfig:
    model_cfg = ModelConfig(
        path=model_path,
        labelmap_path=labelmap_path,
        width=width,
        height=height,
        model_type=model_type,
        input_pixel_format=pixel_format,
        input_tensor=input_tensor,
        input_dtype=input_dtype,
    )
    return ax_mod.AxengineDetectorConfig(
        type="axengine", device=device, model=model_cfg
    )


def _make_fake_axengine_module(
    inputs: list[_FakeMeta],
    outputs: list[_FakeMeta],
    run_outputs: list[np.ndarray],
) -> tuple[types.ModuleType, list[_FakeSession]]:
    created: list[_FakeSession] = []
    mod = types.ModuleType("axengine")

    def _ctor(path: str, provider_options=None) -> _FakeSession:
        sess = _FakeSession(
            path, inputs, outputs, run_outputs, provider_options=provider_options
        )
        created.append(sess)
        return sess

    mod.InferenceSession = _ctor
    return mod, created


def _make_yolo26_tensors(
    size: int = 640, num_classes: int = 80, fill_logit: float = -10.0
) -> tuple[list[_FakeMeta], list[np.ndarray], dict[str, int]]:
    metas: list[_FakeMeta] = []
    outs: list[np.ndarray] = []
    binding: dict[str, int] = {}
    idx = 0
    for stride in (8, 16, 32):
        g = size // stride
        metas.append(_FakeMeta(f"box_{stride}", [1, g, g, 4]))
        outs.append(np.zeros((1, g, g, 4), dtype=np.float32))
        binding[f"s{stride}_box"] = idx
        idx += 1

        metas.append(_FakeMeta(f"cls_{stride}", [1, g, g, num_classes]))
        outs.append(np.full((1, g, g, num_classes), fill_logit, dtype=np.float32))
        binding[f"s{stride}_class"] = idx
        idx += 1
    return metas, outs, binding


def _make_dfl_merged_tensors(
    size: int = 640, num_classes: int = 80, fill_logit: float = -10.0
) -> tuple[list[_FakeMeta], list[np.ndarray]]:
    metas: list[_FakeMeta] = []
    outs: list[np.ndarray] = []
    for stride in (8, 16, 32):
        g = size // stride
        metas.append(_FakeMeta(f"out_{stride}", [1, g, g, 64 + num_classes]))
        arr = np.zeros((1, g, g, 64 + num_classes), dtype=np.float32)
        arr[:, :, :, 64:] = fill_logit
        outs.append(arr)
    return metas, outs


def _make_dfl_split_tensors(
    size: int = 640, num_classes: int = 80, fill_logit: float = -10.0
) -> tuple[list[_FakeMeta], list[np.ndarray]]:
    metas: list[_FakeMeta] = []
    outs: list[np.ndarray] = []
    for stride in (8, 16, 32):
        g = size // stride
        metas.append(_FakeMeta(f"box_{stride}", [1, g, g, 64]))
        outs.append(np.zeros((1, g, g, 64), dtype=np.float32))
        metas.append(_FakeMeta(f"cls_{stride}", [1, g, g, num_classes]))
        outs.append(np.full((1, g, g, num_classes), fill_logit, dtype=np.float32))
    return metas, outs


class TestAxengineDetector(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.local_model = os.path.join(self.tmpdir.name, "custom_yolo26.axmodel")
        with open(self.local_model, "wb") as f:
            f.write(b"fake-axmodel")
        self.labelmap = os.path.join(self.tmpdir.name, "labels.txt")
        with open(self.labelmap, "w") as f:
            f.write("0 person\n2 car\n7 truck\n15 cat\n")

    def tearDown(self):
        self.tmpdir.cleanup()

    def _build_detector(
        self,
        config: ax_mod.AxengineDetectorConfig,
        inputs: list[_FakeMeta],
        outputs: list[_FakeMeta],
        run_outputs: list[np.ndarray],
        cache_dir: str | None = None,
    ) -> tuple[ax_mod.Axengine, _FakeSession]:
        fake_mod, created = _make_fake_axengine_module(inputs, outputs, run_outputs)
        target_cache = cache_dir or os.path.join(self.tmpdir.name, "cache")
        with (
            patch.object(ax_mod.Axengine, "activate_dependencies"),
            patch.object(ax_mod, "model_cache_dir", target_cache),
            patch.dict(sys.modules, {"axengine": fake_mod}),
        ):
            det = ax_mod.Axengine(config)
        return det, created[0]

    def test_preset_yolov9_cached_single_output(self):
        cache_dir = os.path.join(self.tmpdir.name, "ax_cache")
        os.makedirs(cache_dir)
        cached = os.path.join(cache_dir, "frigate-yolov9-tiny.axmodel")
        with open(cached, "wb") as f:
            f.write(b"preset")

        # Single output [1, 84, 2100] with one car detection (class 2)
        out = np.zeros((1, 84, 2100), dtype=np.float32)
        out[0, 0:4, 0] = [160.0, 160.0, 64.0, 64.0]
        out[0, 4 + 2, 0] = 0.85

        cfg = _make_config(
            "frigate-yolov9-tiny",
            self.labelmap,
            width=320,
            height=320,
            pixel_format=PixelFormatEnum.bgr,
        )
        det, sess = self._build_detector(
            cfg,
            [_FakeMeta("images", [1, 320, 320, 3], "uint8")],
            [_FakeMeta("output0", [1, 84, 2100])],
            [out],
            cache_dir=cache_dir,
        )

        self.assertEqual(sess.model_path, cached)
        self.assertEqual(det.output_mode, "single")
        res = det.detect_raw(np.zeros((1, 320, 320, 3), dtype=np.uint8))
        self.assertEqual(res.shape, (20, 6))
        self.assertEqual(int(res[0, 0]), 2)
        self.assertAlmostEqual(float(res[0, 1]), 0.85, places=4)
        self.assertAlmostEqual(float(res[0, 2]), 0.4, places=3)
        self.assertAlmostEqual(float(res[0, 3]), 0.4, places=3)
        self.assertAlmostEqual(float(res[0, 4]), 0.6, places=3)
        self.assertAlmostEqual(float(res[0, 5]), 0.6, places=3)

    def test_preset_downloads_when_missing(self):
        cache_dir = os.path.join(self.tmpdir.name, "nested", "ax_cache")
        cfg = _make_config("frigate-yolov9-tiny", self.labelmap, width=320, height=320)
        fake_mod, created = _make_fake_axengine_module(
            [_FakeMeta("images", [1, 320, 320, 3], "uint8")],
            [_FakeMeta("output0", [1, 84, 2100])],
            [np.zeros((1, 84, 2100), dtype=np.float32)],
        )

        def _fake_urlretrieve(_url: str, dst: str) -> None:
            with open(dst, "wb") as f:
                f.write(b"downloaded")

        with (
            patch.object(ax_mod.Axengine, "activate_dependencies"),
            patch.object(ax_mod, "model_cache_dir", cache_dir),
            patch(
                "urllib.request.urlretrieve", side_effect=_fake_urlretrieve
            ) as mock_dl,
            patch.dict(sys.modules, {"axengine": fake_mod}),
        ):
            ax_mod.Axengine(cfg)

        mock_dl.assert_called_once()
        self.assertTrue(os.path.isfile(created[0].model_path))

    def test_missing_local_axmodel_raises_file_not_found(self):
        missing = os.path.join(self.tmpdir.name, "does_not_exist.axmodel")
        cfg = _make_config(missing, self.labelmap)
        fake_mod, _ = _make_fake_axengine_module([], [], [])
        with (
            patch.object(ax_mod.Axengine, "activate_dependencies"),
            patch.dict(sys.modules, {"axengine": fake_mod}),
            self.assertRaises(FileNotFoundError),
        ):
            ax_mod.Axengine(cfg)

    def test_unsupported_preset_raises_value_error(self):
        cfg = _make_config("unknown-preset-name", self.labelmap)
        fake_mod, _ = _make_fake_axengine_module([], [], [])
        with (
            patch.object(ax_mod.Axengine, "activate_dependencies"),
            patch.dict(sys.modules, {"axengine": fake_mod}),
            self.assertRaises(ValueError) as ctx,
        ):
            ax_mod.Axengine(cfg)
        self.assertIn("frigate-yolov9-", str(ctx.exception))

    def test_yolo26_decode_and_custom_input_name(self):
        metas, outs, b = _make_yolo26_tensors(size=640, num_classes=80)
        # Stride 32 cell (gx=5, gy=4): anchor=(5.5, 4.5), ltrb=(1.5, 0.5, 2.5, 1.5)
        # -> x1=4*32=128 (0.2), y1=4*32=128 (0.2), x2=8*32=256 (0.4), y2=6*32=192 (0.3)
        outs[b["s32_box"]][0, 4, 5] = [1.5, 0.5, 2.5, 1.5]
        outs[b["s32_class"]][0, 4, 5, 15] = 2.0  # cat, sigmoid(2.0) ~= 0.8808

        cfg = _make_config(self.local_model, self.labelmap, width=640, height=640)
        det, sess = self._build_detector(
            cfg,
            [_FakeMeta("input_tensor", [1, 640, 640, 3], "uint8")],
            metas,
            outs,
        )
        self.assertEqual(det.output_mode, "yolo26")
        self.assertEqual(det.input_name, "input_tensor")

        # Pass a non-contiguous view to verify contiguous guard
        non_contig = np.zeros((1, 640, 640, 6), dtype=np.uint8)[:, :, :, ::2]
        self.assertFalse(non_contig.flags["C_CONTIGUOUS"])
        res = det.detect_raw(non_contig)
        self.assertTrue(sess.last_feeds["input_tensor"].flags["C_CONTIGUOUS"])

        self.assertEqual(res.shape, (20, 6))
        self.assertEqual(int(res[0, 0]), 15)
        self.assertAlmostEqual(float(res[0, 1]), 1.0 / (1.0 + np.exp(-2.0)), places=4)
        self.assertAlmostEqual(float(res[0, 2]), 0.2, places=4)
        self.assertAlmostEqual(float(res[0, 3]), 0.2, places=4)
        self.assertAlmostEqual(float(res[0, 4]), 0.3, places=4)
        self.assertAlmostEqual(float(res[0, 5]), 0.4, places=4)
        self.assertEqual(float(res[1, 1]), 0.0)

    def test_yolo26_empty_over20_and_degenerate_boxes(self):
        # Empty detections
        metas, outs, b = _make_yolo26_tensors(size=640, num_classes=17)
        cfg = _make_config(self.local_model, self.labelmap, width=640, height=640)
        det, _ = self._build_detector(
            cfg, [_FakeMeta("images", [1, 640, 640, 3], "uint8")], metas, outs
        )
        self.assertEqual(det.output_mode, "yolo26")
        empty = det.detect_raw(np.zeros((1, 640, 640, 3), dtype=np.uint8))
        self.assertEqual(empty.shape, (20, 6))
        self.assertTrue(np.all(empty == 0))

        # 35 detections -> top 20 sorted strictly descending
        for k in range(35):
            gy, gx = (k // 7) * 3, (k % 7) * 3
            outs[b["s32_box"]][0, gy, gx] = [0.5, 0.5, 0.5, 0.5]
            outs[b["s32_class"]][0, gy, gx, k % 17] = 0.0 + k * 0.1
        top20 = det.detect_raw(np.zeros((1, 640, 640, 3), dtype=np.uint8))
        self.assertTrue(np.all(top20[:, 1] > 0.5))
        self.assertTrue(np.all(np.diff(top20[:, 1]) <= 1e-6))
        self.assertEqual(int(top20[0, 0]), 34 % 17)
        self.assertEqual(int(top20[19, 0]), 15 % 17)

        # Out-of-bounds + degenerate zero-width box
        _, outs2, b2 = _make_yolo26_tensors(size=640, num_classes=17)
        outs2[b2["s32_box"]][0, 0, 0] = [5.0, 5.0, 1.0, 1.0]
        outs2[b2["s32_class"]][0, 0, 0, 2] = 2.0
        outs2[b2["s32_box"]][0, 5, 5] = [-2.0, 0.5, -2.0, 0.5]
        outs2[b2["s32_class"]][0, 5, 5, 0] = 3.0
        det.session._run_outputs = outs2
        clipped = det.detect_raw(np.zeros((1, 640, 640, 3), dtype=np.uint8))
        self.assertEqual(int(clipped[0, 0]), 2)
        self.assertEqual(float(clipped[1, 1]), 0.0)
        self.assertGreaterEqual(float(clipped[0, 2]), 0.0)
        self.assertGreaterEqual(float(clipped[0, 3]), 0.0)
        self.assertLess(float(clipped[0, 2]), float(clipped[0, 4]))
        self.assertLess(float(clipped[0, 3]), float(clipped[0, 5]))

    def test_dfl_merged_yolo11_decode(self):
        metas, outs = _make_dfl_merged_tensors(size=640, num_classes=80)
        # Put a strong peak at DFL bin 2 (distance = 2.0) on all 4 sides at stride 32, cell (4, 4)
        # anchor=(4.5, 4.5), x1=2.5*32=80 (0.125), x2=6.5*32=208 (0.325)
        for side in range(4):
            outs[2][0, 4, 4, side * 16 + 2] = 20.0
        outs[2][0, 4, 4, 64 + 0] = 3.0  # person

        cfg = _make_config(self.local_model, self.labelmap, width=640, height=640)
        det, _ = self._build_detector(
            cfg, [_FakeMeta("images", [1, 640, 640, 3], "uint8")], metas, outs
        )
        self.assertEqual(det.output_mode, "dfl_merged")
        res = det.detect_raw(np.zeros((1, 640, 640, 3), dtype=np.uint8))
        self.assertEqual(int(res[0, 0]), 0)
        self.assertAlmostEqual(float(res[0, 1]), 1.0 / (1.0 + np.exp(-3.0)), places=4)
        self.assertAlmostEqual(float(res[0, 2]), 0.125, places=3)
        self.assertAlmostEqual(float(res[0, 3]), 0.125, places=3)
        self.assertAlmostEqual(float(res[0, 4]), 0.325, places=3)
        self.assertAlmostEqual(float(res[0, 5]), 0.325, places=3)

    def test_dfl_split_yolov8_decode(self):
        metas, outs = _make_dfl_split_tensors(size=640, num_classes=80)
        # Stride 32 is indices 4 (box) and 5 (cls), peak at DFL bin 1 (distance = 1.0) at cell (2, 3)
        # anchor=(3.5, 2.5) -> x1=2.5*32/640=0.125, x2=4.5*32/640=0.225, y1=1.5*32/640=0.075, y2=3.5*32/640=0.175
        for side in range(4):
            outs[4][0, 2, 3, side * 16 + 1] = 20.0
        outs[5][0, 2, 3, 7] = 1.5  # truck

        cfg = _make_config(self.local_model, self.labelmap, width=640, height=640)
        det, _ = self._build_detector(
            cfg, [_FakeMeta("images", [1, 640, 640, 3], "uint8")], metas, outs
        )
        self.assertEqual(det.output_mode, "dfl_split")
        res = det.detect_raw(np.zeros((1, 640, 640, 3), dtype=np.uint8))
        self.assertEqual(int(res[0, 0]), 7)
        self.assertAlmostEqual(float(res[0, 1]), 1.0 / (1.0 + np.exp(-1.5)), places=4)
        self.assertAlmostEqual(float(res[0, 2]), 0.075, places=3)
        self.assertAlmostEqual(float(res[0, 3]), 0.125, places=3)
        self.assertAlmostEqual(float(res[0, 4]), 0.175, places=3)
        self.assertAlmostEqual(float(res[0, 5]), 0.225, places=3)

    def test_unsupported_model_type_raises(self):
        metas, outs, _ = _make_yolo26_tensors()
        cfg = _make_config(
            self.local_model, self.labelmap, model_type=ModelTypeEnum.ssd
        )
        det, _ = self._build_detector(
            cfg, [_FakeMeta("images", [1, 640, 640, 3], "uint8")], metas, outs
        )
        with self.assertRaises(ValueError):
            det.detect_raw(np.zeros((1, 640, 640, 3), dtype=np.uint8))

    def test_input_shape_mismatch_raises_value_error(self):
        metas, outs, _ = _make_yolo26_tensors(size=640)
        cfg = _make_config(self.local_model, self.labelmap, width=320, height=320)
        with self.assertRaises(ValueError) as ctx:
            self._build_detector(
                cfg, [_FakeMeta("images", [1, 640, 640, 3], "uint8")], metas, outs
            )
        self.assertIn("640x640", str(ctx.exception))
        self.assertIn("320x320", str(ctx.exception))

        # NCHW compiled size mismatch also caught
        cfg_nchw = _make_config(
            self.local_model,
            self.labelmap,
            width=320,
            height=320,
            input_tensor=InputTensorEnum.nchw,
        )
        with self.assertRaises(ValueError) as ctx2:
            self._build_detector(
                cfg_nchw, [_FakeMeta("images", [1, 3, 640, 640], "uint8")], metas, outs
            )
        self.assertIn("640x640", str(ctx2.exception))

    def test_input_layout_and_dtype_mismatch_raises_value_error(self):
        metas, outs, _ = _make_yolo26_tensors(size=640)
        # Compiled NCHW vs configured NHWC
        cfg = _make_config(
            self.local_model,
            self.labelmap,
            width=640,
            height=640,
            input_tensor=InputTensorEnum.nhwc,
        )
        with self.assertRaises(ValueError) as ctx:
            self._build_detector(
                cfg, [_FakeMeta("images", [1, 3, 640, 640], "uint8")], metas, outs
            )
        self.assertIn("nchw", str(ctx.exception))

        # Compiled float32 vs configured int
        with self.assertRaises(ValueError) as ctx2:
            self._build_detector(
                cfg, [_FakeMeta("images", [1, 640, 640, 3], "float32")], metas, outs
            )
        self.assertIn("floating-point", str(ctx2.exception))

        # Compiled uint8 vs configured float
        cfg_float = _make_config(
            self.local_model,
            self.labelmap,
            width=640,
            height=640,
            input_dtype=InputDTypeEnum.float,
        )
        with self.assertRaises(ValueError) as ctx3:
            self._build_detector(
                cfg_float, [_FakeMeta("images", [1, 640, 640, 3], "uint8")], metas, outs
            )
        self.assertIn("integer", str(ctx3.exception))

    def test_device_option_passed_to_inference_session(self):
        metas, outs, _ = _make_yolo26_tensors(size=640)
        cfg_default = _make_config(self.local_model, self.labelmap)
        _, sess_default = self._build_detector(
            cfg_default, [_FakeMeta("images", [1, 640, 640, 3], "uint8")], metas, outs
        )
        self.assertIsNone(sess_default.provider_options)

        cfg_dev1 = _make_config(self.local_model, self.labelmap, device=1)
        _, sess_dev1 = self._build_detector(
            cfg_dev1, [_FakeMeta("images", [1, 640, 640, 3], "uint8")], metas, outs
        )
        self.assertEqual(sess_dev1.provider_options, [{"device_id": 1}])

    def test_low_score_detections_survive_pre_nms_floor(self):
        # Verify scores between 0.25 and 0.39 survive pre-NMS filtering (for min_score: 0.3),
        # while scores below 0.25 are filtered out.
        metas, outs, b = _make_yolo26_tensors(size=640, num_classes=80)
        logit_35 = float(np.log(0.35 / 0.65))
        logit_27 = float(np.log(0.27 / 0.73))
        logit_20 = float(np.log(0.20 / 0.80))

        outs[b["s32_box"]][0, 2, 2] = [1.0, 1.0, 1.0, 1.0]
        outs[b["s32_class"]][0, 2, 2, 0] = logit_35
        outs[b["s32_box"]][0, 8, 8] = [1.0, 1.0, 1.0, 1.0]
        outs[b["s32_class"]][0, 8, 8, 2] = logit_27
        outs[b["s32_box"]][0, 14, 14] = [1.0, 1.0, 1.0, 1.0]
        outs[b["s32_class"]][0, 14, 14, 15] = logit_20

        cfg = _make_config(self.local_model, self.labelmap)
        det, _ = self._build_detector(
            cfg, [_FakeMeta("images", [1, 640, 640, 3], "uint8")], metas, outs
        )
        res = det.detect_raw(np.zeros((1, 640, 640, 3), dtype=np.uint8))
        self.assertEqual(int(res[0, 0]), 0)
        self.assertAlmostEqual(float(res[0, 1]), 0.35, places=3)
        self.assertEqual(int(res[1, 0]), 2)
        self.assertAlmostEqual(float(res[1, 1]), 0.27, places=3)
        self.assertEqual(float(res[2, 1]), 0.0)

        # Also verify DFL path preserves 0.30 score
        dfl_metas, dfl_outs = _make_dfl_merged_tensors(size=640, num_classes=80)
        for side in range(4):
            dfl_outs[2][0, 4, 4, side * 16 + 1] = 20.0
        dfl_outs[2][0, 4, 4, 64 + 2] = float(np.log(0.30 / 0.70))
        det_dfl, _ = self._build_detector(
            cfg, [_FakeMeta("images", [1, 640, 640, 3], "uint8")], dfl_metas, dfl_outs
        )
        res_dfl = det_dfl.detect_raw(np.zeros((1, 640, 640, 3), dtype=np.uint8))
        self.assertEqual(int(res_dfl[0, 0]), 2)
        self.assertAlmostEqual(float(res_dfl[0, 1]), 0.30, places=3)


if __name__ == "__main__":
    unittest.main()
