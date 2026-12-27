"""Offline unit tests for AXEngine MobileCLIP2-S2 semantic search backend."""

import gzip
import io
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from frigate.embeddings.axengine import mobileclip2_embedding as mc_mod


def _write_minimal_bpe_vocab(path: str) -> None:
    """Write a valid gzipped BPE merge table with standard OpenAI CLIP line count."""
    lines = ["#version: 0.2", "c a", "ca t</w>", "c ar</w>", "a </w>", "th e</w>"]
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


class _FakeMeta:
    def __init__(self, name: str, shape: list[int], dtype: str = "float32"):
        self.name = name
        self.shape = shape
        self.dtype = dtype


class _FakeSession:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.is_text = "text_encoder" in model_path
        self.calls: list[np.ndarray] = []
        self.active_threads = 0
        self.max_concurrent = 0
        self._lock = threading.Lock()

    def get_inputs(self) -> list[_FakeMeta]:
        if self.is_text:
            return [_FakeMeta("text", [3, 77], "int32")]
        return [_FakeMeta("image", [1, 3, 256, 256], "float32")]

    def run(self, _outs, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        with self._lock:
            self.active_threads += 1
            self.max_concurrent = max(self.max_concurrent, self.active_threads)
        try:
            time.sleep(0.005)
            arr = next(iter(feeds.values()))
            self.calls.append(arr.copy())
            if self.is_text:
                assert arr.shape == (3, 77) and arr.dtype == np.int32
                out = np.zeros((3, 512), dtype=np.float32)
                for row in range(3):
                    out[row, 0] = float(arr[row, 1]) + 1.0
                    out[row, 1] = float(row + 1)
                return [out]
            assert arr.shape == (1, 3, 256, 256) and arr.dtype == np.float32
            out = np.zeros((1, 512), dtype=np.float32)
            out[0, 0] = float(arr.mean()) + 1.0
            out[0, 2] = 0.5
            return [out]
        finally:
            with self._lock:
                self.active_threads -= 1


class TestAXEngineMobileCLIP2Embedding(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.model_dir = os.path.join(self.tmpdir.name, mc_mod.MODEL_NAME)
        os.makedirs(self.model_dir, exist_ok=True)
        self.vision_file = os.path.join(self.model_dir, mc_mod.VISION_MODEL_FILE)
        self.text_file = os.path.join(self.model_dir, mc_mod.TEXT_MODEL_FILE)
        self.bpe_file = os.path.join(self.model_dir, mc_mod.BPE_VOCAB_FILE)
        for p in (self.vision_file, self.text_file):
            with open(p, "wb") as f:
                f.write(b"fake-axmodel")
        _write_minimal_bpe_vocab(self.bpe_file)
        self.requestor = MagicMock()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _build_embedding(self):
        created: list[_FakeSession] = []
        fake_mod = types.ModuleType("axengine")

        def _ctor(path: str) -> _FakeSession:
            sess = _FakeSession(path)
            created.append(sess)
            return sess

        fake_mod.InferenceSession = _ctor
        with (
            patch.object(mc_mod, "MODEL_CACHE_DIR", self.tmpdir.name),
            patch.object(mc_mod, "ensure_installed") as mock_install,
            patch.object(mc_mod, "activate") as mock_activate,
            patch.dict(sys.modules, {"axengine": fake_mod}),
        ):
            emb = mc_mod.AXEngineMobileCLIP2Embedding(requestor=self.requestor)
        return emb, created, mock_install, mock_activate

    def test_tokenizer_cleaning_and_truncation(self):
        tok = mc_mod.ClipSimpleTokenizer(self.bpe_file)
        arr = tok.encode_to_array(["  A   Cat &amp; Car  ", "word " * 120])
        self.assertEqual(arr.shape, (2, 77))
        self.assertEqual(arr.dtype, np.int32)
        self.assertEqual(int(arr[0, 0]), tok.sot_id)
        self.assertIn(tok.eot_id, arr[0].tolist())
        # Truncated sequence must end with eot_id at index 76
        self.assertEqual(int(arr[1, 0]), tok.sot_id)
        self.assertEqual(int(arr[1, 76]), tok.eot_id)

    def test_l2_normalize_and_pad_preserves_cosine_similarity(self):
        rng = np.random.default_rng(42)
        a = rng.standard_normal((4, 512)).astype(np.float32) * 10.0
        b = rng.standard_normal((4, 512)).astype(np.float32) * 3.0

        a_pad = mc_mod.l2_normalize_and_pad(a, 768)
        b_pad = mc_mod.l2_normalize_and_pad(b, 768)

        self.assertEqual(a_pad.shape, (4, 768))
        self.assertEqual(a_pad.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(a_pad, axis=-1), 1.0, atol=1e-5)
        np.testing.assert_array_equal(a_pad[:, 512:], 0.0)

        # Cosine similarity in 768-dim must equal cosine similarity in 512-dim
        cos_512 = np.sum(
            (a / np.linalg.norm(a, axis=-1, keepdims=True))
            * (b / np.linalg.norm(b, axis=-1, keepdims=True)),
            axis=-1,
        )
        cos_768 = np.sum(a_pad * b_pad, axis=-1)
        np.testing.assert_allclose(cos_768, cos_512, atol=1e-5)

    def test_cached_init_and_runtime_deps(self):
        emb, created, mock_install, mock_activate = self._build_embedding()
        mock_install.assert_called_once_with(mc_mod.AXENGINE_MANIFEST)
        mock_activate.assert_called_once_with(mc_mod.AXENGINE_MANIFEST)
        self.assertEqual(len(created), 2)
        self.assertEqual(emb.vision_input_name, "image")
        self.assertEqual(emb.text_input_name, "text")
        self.assertEqual(self.requestor.send_data.call_count, 3)

    def test_image_preprocessing_aspect_ratios_and_formats(self):
        emb, _, _, _ = self._build_embedding()
        # Wide image (640x360) as JPEG bytes
        wide = Image.new("RGB", (640, 360), color=(255, 128, 0))
        buf = io.BytesIO()
        wide.save(buf, format="JPEG")
        t_wide = emb._preprocess_image(buf.getvalue())
        self.assertEqual(t_wide.shape, (1, 3, 256, 256))
        self.assertEqual(t_wide.dtype, np.float32)
        self.assertGreaterEqual(float(t_wide.min()), 0.0)
        self.assertLessEqual(float(t_wide.max()), 1.0)
        self.assertGreater(float(t_wide[0, 0].mean()), 0.9)  # Red channel ~1.0

        # Tall grayscale PIL image (100x300)
        tall = Image.new("L", (100, 300), color=128)
        t_tall = emb._preprocess_image(tall)
        self.assertEqual(t_tall.shape, (1, 3, 256, 256))

        # NumPy array input
        arr = np.full((200, 200, 3), 64, dtype=np.uint8)
        t_arr = emb._preprocess_image(arr)
        self.assertEqual(t_arr.shape, (1, 3, 256, 256))
        self.assertAlmostEqual(float(t_arr.mean()), 64.0 / 255.0, places=3)

    def test_text_batch3_chunking_and_vision_embedding(self):
        emb, created, _, _ = self._build_embedding()
        vis_sess, txt_sess = created[0], created[1]

        # 1 text -> 1 batch-3 call
        r1 = emb(["a cat"], embedding_type="text")
        self.assertEqual(len(r1), 1)
        self.assertEqual(r1[0].shape, (768,))
        self.assertAlmostEqual(float(np.linalg.norm(r1[0])), 1.0, places=5)
        self.assertEqual(len(txt_sess.calls), 1)
        # Tail rows 1 and 2 must be zero-padded
        self.assertTrue(np.all(txt_sess.calls[0][1:] == 0))

        # 7 texts -> 3 batch-3 calls (3 + 3 + 1)
        r7 = emb([f"query {i}" for i in range(7)], embedding_type="text")
        self.assertEqual(len(r7), 7)
        self.assertEqual(len(txt_sess.calls), 4)

        # 2 images -> 2 batch-1 calls
        img1 = Image.new("RGB", (320, 240), color=(10, 20, 30))
        img2 = Image.new("RGB", (320, 240), color=(200, 150, 100))
        rv = emb([img1, img2], embedding_type="vision")
        self.assertEqual(len(rv), 2)
        self.assertEqual(rv[0].shape, (768,))
        self.assertEqual(len(vis_sess.calls), 2)

    def test_thread_serialization_lock(self):
        emb, created, _, _ = self._build_embedding()
        vis_sess, txt_sess = created[0], created[1]
        img = Image.new("RGB", (128, 128), color=(50, 100, 150))
        errors: list[Exception] = []

        def _worker(kind: str):
            try:
                for _ in range(3):
                    if kind == "text":
                        out = emb(["a car"], embedding_type="text")
                    else:
                        out = emb([img], embedding_type="vision")
                    self.assertEqual(out[0].shape, (768,))
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=_worker, args=("text",)),
            threading.Thread(target=_worker, args=("vision",)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(vis_sess.max_concurrent, 1)
        self.assertEqual(txt_sess.max_concurrent, 1)


if __name__ == "__main__":
    unittest.main()
