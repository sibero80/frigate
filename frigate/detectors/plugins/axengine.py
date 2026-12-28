import logging
import os
import re
import urllib.request
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import ConfigDict, Field

from frigate.const import MODEL_CACHE_DIR
from frigate.detectors.detection_api import DetectionApi
from frigate.detectors.detector_config import (
    BaseDetectorConfig,
    InputDTypeEnum,
    InputTensorEnum,
    ModelTypeEnum,
)
from frigate.util.model import post_process_yolo, xyxy_to_xywh_for_nms
from frigate.util.runtime_deps import Artifact, ArtifactKind, RuntimeManifest

logger = logging.getLogger(__name__)

DETECTOR_KEY = "axengine"

# The AXEngine python package is installed at first start rather than shipped
# in the image; its native libraries are bind mounted from the host.
AXENGINE_VERSION = "0.1.3"
AXENGINE_MANIFEST = RuntimeManifest(
    name=DETECTOR_KEY,
    version=AXENGINE_VERSION,
    artifacts=(
        Artifact(
            url=f"https://github.com/AXERA-TECH/pyaxengine/releases/download/{AXENGINE_VERSION}-frigate/axengine-{AXENGINE_VERSION}-py3-none-any.whl",
            sha256="e995b8a887b067dc3456512aae2fa9c84f70e708c28b11caf184efdc254c64ae",
            kind=ArtifactKind.wheel,
        ),
    ),
    import_check="axengine",
)

supported_models = {
    ModelTypeEnum.yologeneric: "frigate-yolov9-.*$",
}

model_cache_dir = os.path.join(MODEL_CACHE_DIR, "axengine_cache/")

_STRIDES = (8, 16, 32)
_DFL_REG_MAX = 16
_DFL_CHANNELS = 4 * _DFL_REG_MAX
_DFL_BINS = np.arange(_DFL_REG_MAX, dtype=np.float32)
_DEFAULT_SCORE_THRESHOLD = 0.25
_DEFAULT_NMS_THRESHOLD = 0.45


def _finalize_detections(
    boxes_list: list[np.ndarray],
    scores_list: list[np.ndarray],
    classes_list: list[np.ndarray],
    width: int,
    height: int,
    score_threshold: float,
    nms_threshold: float,
) -> np.ndarray:
    """Clip boxes, run class-aware NMS, sort descending, and pack into (20, 6) float32."""
    detections = np.zeros((20, 6), np.float32)
    if not boxes_list:
        return detections

    boxes = np.concatenate(boxes_list, axis=0)
    scores = np.concatenate(scores_list, axis=0)
    classes = np.concatenate(classes_list, axis=0)

    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(width))
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(height))
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    if not np.any(valid):
        return detections

    boxes = boxes[valid]
    scores = scores[valid]
    classes = classes[valid]

    keep_all: list[int] = []
    for cls_id in np.unique(classes):
        idx = np.flatnonzero(classes == cls_id)
        keep = cv2.dnn.NMSBoxes(
            xyxy_to_xywh_for_nms(boxes[idx]).tolist(),
            scores[idx].tolist(),
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
        )
        if len(keep) > 0:
            keep_all.extend(idx[np.asarray(keep).reshape(-1)].tolist())

    if not keep_all:
        return detections

    keep_arr = np.asarray(keep_all, dtype=np.int64)
    # Sort strictly descending by confidence; Frigate stops reading at the first d[1] < threshold
    order = keep_arr[np.argsort(scores[keep_arr])[::-1][:20]]
    inv_w = 1.0 / float(width)
    inv_h = 1.0 / float(height)
    for i, idx in enumerate(order):
        x1, y1, x2, y2 = boxes[idx]
        detections[i] = [
            float(classes[idx]),
            float(scores[idx]),
            float(y1 * inv_h),
            float(x1 * inv_w),
            float(y2 * inv_h),
            float(x2 * inv_w),
        ]
    return detections


def _post_process_yolo26(
    outputs: list[np.ndarray],
    binding: dict[str, int],
    width: int,
    height: int,
    score_threshold: float = _DEFAULT_SCORE_THRESHOLD,
    nms_threshold: float = _DEFAULT_NMS_THRESHOLD,
) -> np.ndarray:
    """Decode Pulsar2 YOLO26 6-output axmodels (ltrb box[4] + class[C] per stride)."""
    logit_min = float(np.log(score_threshold / (1.0 - score_threshold)))
    boxes_list: list[np.ndarray] = []
    scores_list: list[np.ndarray] = []
    classes_list: list[np.ndarray] = []

    for stride in _STRIDES:
        logits = outputs[binding[f"s{stride}_class"]][0]
        max_logit = logits.max(axis=2)
        gy, gx = np.nonzero(max_logit >= logit_min)
        if gx.size == 0:
            continue

        best_cls = np.argmax(logits[gy, gx], axis=1)
        best_logit = max_logit[gy, gx]
        dist = outputs[binding[f"s{stride}_box"]][0, gy, gx]

        ax = gx.astype(np.float32) + 0.5
        ay = gy.astype(np.float32) + 0.5
        x1 = (ax - dist[:, 0]) * stride
        y1 = (ay - dist[:, 1]) * stride
        x2 = (ax + dist[:, 2]) * stride
        y2 = (ay + dist[:, 3]) * stride

        boxes_list.append(np.stack((x1, y1, x2, y2), axis=1))
        scores_list.append(1.0 / (1.0 + np.exp(-best_logit)))
        classes_list.append(best_cls)

    return _finalize_detections(
        boxes_list,
        scores_list,
        classes_list,
        width,
        height,
        score_threshold,
        nms_threshold,
    )


def _post_process_yolo_dfl(
    outputs: list[np.ndarray],
    binding: dict[str, int],
    mode: str,
    width: int,
    height: int,
    score_threshold: float = _DEFAULT_SCORE_THRESHOLD,
    nms_threshold: float = _DEFAULT_NMS_THRESHOLD,
) -> np.ndarray:
    """Decode Pulsar2 DFL (reg_max=16) YOLO11 (3x 64+C) and YOLOv8 (6x 64/C) axmodels."""
    logit_min = float(np.log(score_threshold / (1.0 - score_threshold)))
    boxes_list: list[np.ndarray] = []
    scores_list: list[np.ndarray] = []
    classes_list: list[np.ndarray] = []

    for stride in _STRIDES:
        if mode == "dfl_merged":
            raw = outputs[binding[f"s{stride}"]][0]
            bbox_raw = raw[:, :, :_DFL_CHANNELS]
            logits = raw[:, :, _DFL_CHANNELS:]
        else:
            bbox_raw = outputs[binding[f"s{stride}_box"]][0]
            logits = outputs[binding[f"s{stride}_class"]][0]

        max_logit = logits.max(axis=2)
        gy, gx = np.nonzero(max_logit >= logit_min)
        if gx.size == 0:
            continue

        best_cls = np.argmax(logits[gy, gx], axis=1)
        best_logit = max_logit[gy, gx]

        dfl = bbox_raw[gy, gx].reshape(-1, 4, _DFL_REG_MAX)
        dfl = dfl - np.max(dfl, axis=-1, keepdims=True)
        e = np.exp(dfl)
        prob = e / np.sum(e, axis=-1, keepdims=True)
        dist = np.sum(prob * _DFL_BINS, axis=-1)

        ax = gx.astype(np.float32) + 0.5
        ay = gy.astype(np.float32) + 0.5
        x1 = (ax - dist[:, 0]) * stride
        y1 = (ay - dist[:, 1]) * stride
        x2 = (ax + dist[:, 2]) * stride
        y2 = (ay + dist[:, 3]) * stride

        boxes_list.append(np.stack((x1, y1, x2, y2), axis=1))
        scores_list.append(1.0 / (1.0 + np.exp(-best_logit)))
        classes_list.append(best_cls)

    return _finalize_detections(
        boxes_list,
        scores_list,
        classes_list,
        width,
        height,
        score_threshold,
        nms_threshold,
    )


class AxengineDetectorConfig(BaseDetectorConfig):
    """AXERA AX650N/AX8850N NPU detector running compiled .axmodel files via the AXEngine runtime."""

    model_config = ConfigDict(
        title="AXEngine NPU",
    )

    type: Literal[DETECTOR_KEY]
    device: int | None = Field(
        default=None,
        ge=0,
        title="Device Index",
        description="AXERA NPU device index for multi-card setups (defaults to device 0 when unset).",
    )


class Axengine(DetectionApi):
    type_key = DETECTOR_KEY
    runtime_manifest = AXENGINE_MANIFEST

    def __init__(self, config: AxengineDetectorConfig):
        self.activate_dependencies()

        try:
            import axengine as axe
        except ModuleNotFoundError:
            raise ImportError(
                "AXEngine is not installed. Frigate installs it at startup when an "
                "axengine detector is configured; check the startup log for errors."
            ) from None

        logger.info("__init__ axengine")
        super().__init__(config)
        self.height = config.model.height
        self.width = config.model.width
        model_path = config.model.path or "frigate-yolov9-tiny"
        model_props = self.parse_model_input(model_path)
        if config.device is not None:
            self.session = axe.InferenceSession(
                model_props["path"],
                provider_options=[{"device_id": config.device}],
            )
        else:
            self.session = axe.InferenceSession(model_props["path"])
        inputs = self.session.get_inputs()
        self.input_name = inputs[0].name if inputs else "images"
        self._validate_input_tensor(inputs, model_props["path"])
        self.output_mode, self.output_binding = self._detect_output_layout()
        logger.info(
            "AXEngine loaded %s (input=%s, size=%dx%d, device=%s, output_mode=%s)",
            model_props["path"],
            self.input_name,
            self.width,
            self.height,
            config.device if config.device is not None else "default",
            self.output_mode,
        )

    def _validate_input_tensor(self, inputs: list[Any], model_path: str) -> None:
        """Validate compiled .axmodel input dimensions, layout, and dtype against config."""
        if not inputs:
            return

        meta = inputs[0]
        shape = tuple(meta.shape)
        dtype_name = str(meta.dtype).lower()
        model_cfg = self.detector_config.model

        if len(shape) == 4 and all(isinstance(d, int) and d > 0 for d in shape):
            compiled_layout: InputTensorEnum | None = None
            compiled_h: int | None = None
            compiled_w: int | None = None

            if shape[3] == 3 and shape[1] != 3:
                compiled_layout = InputTensorEnum.nhwc
                compiled_h, compiled_w = shape[1], shape[2]
            elif shape[1] == 3 and shape[3] != 3:
                compiled_layout = InputTensorEnum.nchw
                compiled_h, compiled_w = shape[2], shape[3]

            if compiled_layout is not None and model_cfg.input_tensor is not None:
                if model_cfg.input_tensor != compiled_layout:
                    raise ValueError(
                        f"AXEngine model '{model_path}' expects {compiled_layout.value} "
                        f"input (shape {list(shape)}, dtype {dtype_name}), but config "
                        f"specifies input_tensor: {model_cfg.input_tensor.value}"
                    )

            if (
                compiled_h is not None
                and compiled_w is not None
                and (compiled_w != self.width or compiled_h != self.height)
            ):
                raise ValueError(
                    f"AXEngine model '{model_path}' expects input size "
                    f"{compiled_w}x{compiled_h} (shape {list(shape)}, dtype {dtype_name}), "
                    f"but config specifies {self.width}x{self.height}. Update "
                    "model.width and model.height to match the compiled .axmodel"
                )

        if model_cfg.input_dtype is not None and dtype_name:
            is_compiled_int = dtype_name in ("uint8", "int8")
            is_compiled_float = dtype_name in ("float32", "float16")
            if is_compiled_int and model_cfg.input_dtype != InputDTypeEnum.int:
                raise ValueError(
                    f"AXEngine model '{model_path}' expects integer input dtype "
                    f"({dtype_name}), but config specifies input_dtype: "
                    f"{model_cfg.input_dtype.value}"
                )
            if is_compiled_float and model_cfg.input_dtype == InputDTypeEnum.int:
                raise ValueError(
                    f"AXEngine model '{model_path}' expects floating-point input dtype "
                    f"({dtype_name}), but config specifies input_dtype: int"
                )

    def _detect_output_layout(self) -> tuple[str, dict[str, int]]:
        outs = self.session.get_outputs()
        if len(outs) == 1:
            return "single", {}

        shapes = [tuple(o.shape) for o in outs]
        if any(len(s) != 4 or s[0] != 1 for s in shapes):
            return "single", {}

        if len(outs) == 6:
            grid_dims = {(self.height // s, self.width // s): s for s in _STRIDES}
            for box_ch, mode_name in ((4, "yolo26"), (_DFL_CHANNELS, "dfl_split")):
                binding: dict[str, int] = {}
                cls_channels: set[int] = set()
                for idx, shape in enumerate(shapes):
                    stride = grid_dims.get((shape[1], shape[2]))
                    if stride is None:
                        continue
                    ch = shape[3]
                    if ch == box_ch and f"s{stride}_box" not in binding:
                        binding[f"s{stride}_box"] = idx
                    elif ch != box_ch and ch >= 1:
                        binding[f"s{stride}_class"] = idx
                        cls_channels.add(ch)
                if len(binding) == 6 and len(cls_channels) == 1:
                    return mode_name, binding

        if len(outs) == 3:
            grid_dims = {(self.height // s, self.width // s): s for s in _STRIDES}
            binding = {}
            ch_set: set[int] = set()
            for idx, shape in enumerate(shapes):
                stride = grid_dims.get((shape[1], shape[2]))
                if stride is not None and shape[3] > _DFL_CHANNELS:
                    binding[f"s{stride}"] = idx
                    ch_set.add(shape[3])
            if len(binding) == 3 and len(ch_set) == 1:
                return "dfl_merged", binding

        return "single", {}

    def __del__(self):
        pass

    def parse_model_input(self, model_path: str) -> dict[str, Any]:
        model_props: dict[str, Any] = {}

        if model_path.endswith(".axmodel"):
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f"AXEngine model file not found: {model_path}")
            model_props["preset"] = False
            model_props["path"] = model_path
            model_props["model_type"] = ModelTypeEnum.yologeneric
            return model_props

        model_props["preset"] = True
        model_matched = False

        for model_type, pattern in supported_models.items():
            if re.match(pattern, model_path):
                model_matched = True
                model_props["model_type"] = model_type

        if model_matched:
            model_props["filename"] = model_path + ".axmodel"
            model_props["path"] = os.path.join(model_cache_dir, model_props["filename"])

            if not os.path.isfile(model_props["path"]):
                self.download_model(model_props["filename"])
        else:
            supported_models_str = ", ".join(supported_models.values())
            raise ValueError(
                f"Model {model_path} is unsupported. Provide a local .axmodel file path "
                f"or choose a preset matching: {supported_models_str}"
            )
        return model_props

    def download_model(self, filename: str) -> None:
        os.makedirs(model_cache_dir, exist_ok=True)

        hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
        urllib.request.urlretrieve(
            f"{hf_endpoint}/AXERA-TECH/frigate-resource/resolve/axmodel/{filename}",
            os.path.join(model_cache_dir, filename),
        )

    def detect_raw(self, tensor_input: np.ndarray) -> np.ndarray:
        results = self.session.run(
            None, {self.input_name: np.ascontiguousarray(tensor_input)}
        )
        if self.detector_config.model.model_type != ModelTypeEnum.yologeneric:
            raise ValueError(
                f'Model type "{self.detector_config.model.model_type}" is currently not supported.'
            )
        if self.output_mode == "yolo26":
            return _post_process_yolo26(
                results, self.output_binding, self.width, self.height
            )
        if self.output_mode in ("dfl_merged", "dfl_split"):
            return _post_process_yolo_dfl(
                results,
                self.output_binding,
                self.output_mode,
                self.width,
                self.height,
            )
        return post_process_yolo(results, self.width, self.height)
