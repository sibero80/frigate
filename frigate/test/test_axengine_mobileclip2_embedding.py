"""Offline unit tests for AXEngine MobileCLIP2 semantic search backend."""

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

# Real OpenAI CLIP merge indices for "a photo of a cat" (48,894 total merges)
_REAL_CLIP_MERGES = {
    19: "t o</w>",
    24: "a t</w>",
    27: "o f</w>",
    94: "h o",
    233: "p h",
    260: "c a",
    304: "p ho",
    613: "pho to</w>",
    1856: "c at</w>",
}


def _write_golden_bpe_vocab(path: str) -> None:
    """Write a full-size (48,894-merge) gzipped BPE vocab preserving real CLIP IDs."""
    total_merges = 49152 - 256 - 2
    lines = ["#version: 0.2"]
    for idx in range(total_merges):
        if idx in _REAL_CLIP_MERGES:
            lines.append(_REAL_CLIP_MERGES[idx])
        else:
            lines.append(f"z{idx} x")
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


class _FakeMeta:
    def __init__(self, name: str, shape: list, dtype: str = "float32"):
        self.name = name
        self.shape = shape
        self.dtype = dtype


class _FakeSession:
    def __init__(self, model_path: str, text_batch: int | str = 3, emb_dim: int = 512):
        self.model_path = model_path
        self.is_text = "text_encoder" in model_path
        self.text_batch = text_batch
        self.emb_dim = emb_dim
        self.calls: list[np.ndarray] = []
        self.active_threads = 0
        self.max_concurrent = 0
        self._lock = threading.Lock()

    def get_inputs(self) -> list[_FakeMeta]:
        if self.is_text:
            return [_FakeMeta("text", [self.text_batch, 77], "int32")]
        return [_FakeMeta("image", [1, 3, 256, 256], "float32")]

    def run(self, _outs, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        with self._lock:
            self.active_threads += 1
            self.max_concurrent = max(self.max_concurrent, self.active_threads)
        try:
            time.sleep(0.003)
            arr = next(iter(feeds.values()))
            self.calls.append(arr.copy())
            if self.is_text:
                expected_bs = self.text_batch if isinstance(self.text_batch, int) else 1
                assert arr.shape == (expected_bs, 77) and arr.dtype == np.int32
                out = np.zeros((expected_bs, self.emb_dim), dtype=np.float32)
                for row in range(expected_bs):
                    out[row, 0] = float(arr[row, 1]) + 1.0
                    out[row, 1] = float(row + 1)
                return [out]
            assert arr.shape == (1, 3, 256, 256) and arr.dtype == np.float32
            out = np.zeros((1, self.emb_dim), dtype=np.float32)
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
        for size in ("small", "large"):
            _, vis_f, txt_f = mc_mod.get_model_files(size)
            for fname in (vis_f, txt_f):
                with open(os.path.join(self.model_dir, fname), "wb") as f:
                    f.write(b"fake-axmodel")
        self.bpe_file = os.path.join(self.model_dir, mc_mod.BPE_VOCAB_FILE)
        _write_golden_bpe_vocab(self.bpe_file)
        self.requestor = MagicMock()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _build_embedding(
        self,
        model_size: str = "small",
        text_batch: int | str = 3,
        providers: list[str] | None = None,
    ):
        created: list[_FakeSession] = []
        fake_mod = types.ModuleType("axengine")
        emb_dim = 768 if model_size == "large" else 512

        def _ctor(path: str) -> _FakeSession:
            sess = _FakeSession(path, text_batch=text_batch, emb_dim=emb_dim)
            created.append(sess)
            return sess

        fake_mod.InferenceSession = _ctor
        fake_mod.get_available_providers = lambda: (
            ["AXCLRTExecutionProvider"] if providers is None else providers
        )
        with (
            patch.object(mc_mod, "MODEL_CACHE_DIR", self.tmpdir.name),
            patch.object(mc_mod, "ensure_installed") as mock_install,
            patch.object(mc_mod, "activate") as mock_activate,
            patch.dict(sys.modules, {"axengine": fake_mod}),
        ):
            emb = mc_mod.AXEngineMobileCLIP2Embedding(
                requestor=self.requestor, model_size=model_size
            )
        return emb, created, mock_install, mock_activate

    def test_golden_clip_token_ids_and_bounded_cache(self):
        tok = mc_mod.ClipSimpleTokenizer(self.bpe_file)
        self.assertEqual(tok.sot_id, 49406)
        self.assertEqual(tok.eot_id, 49407)

        arr = tok.encode_to_array(["a photo of a cat", "  A   PHOTO of a CAT  "])
        expected = [49406, 320, 1125, 539, 320, 2368, 49407] + [0] * 70
        self.assertEqual(arr.shape, (2, 77))
        self.assertEqual(arr.dtype, np.int32)
        self.assertEqual(arr[0].tolist(), expected)
        self.assertEqual(arr[1].tolist(), expected)

        # Truncation keeps eot_id at index 76
        trunc = tok.encode_to_array(["cat " * 120])
        self.assertEqual(int(trunc[0, 0]), 49406)
        self.assertEqual(int(trunc[0, 76]), 49407)

        # Bounded LRU cache
        info = tok._bpe_cached.cache_info()
        self.assertEqual(info.maxsize, 8192)
        self.assertGreater(info.hits, 0)

    def test_cosine_distance_invariance_after_768_padding(self):
        rng = np.random.default_rng(42)
        a = rng.standard_normal((8, 512)).astype(np.float32) * 10.0
        b = rng.standard_normal((8, 512)).astype(np.float32) * 3.0

        a_pad = mc_mod.l2_normalize_and_pad(a, 768)
        b_pad = mc_mod.l2_normalize_and_pad(b, 768)

        self.assertEqual(a_pad.shape, (8, 768))
        self.assertEqual(a_pad.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(a_pad, axis=-1), 1.0, atol=1e-5)
        np.testing.assert_array_equal(a_pad[:, 512:], 0.0)

        a_unit = a / np.linalg.norm(a, axis=-1, keepdims=True)
        b_unit = b / np.linalg.norm(b, axis=-1, keepdims=True)
        dist_512 = 1.0 - np.sum(a_unit * b_unit, axis=-1)
        dist_768 = 1.0 - np.sum(a_pad * b_pad, axis=-1)
        np.testing.assert_allclose(dist_768, dist_512, atol=1e-5)

    def test_model_size_small_vs_large(self):
        emb_s, created_s, mock_install, mock_activate = self._build_embedding("small")
        mock_install.assert_called_once_with(mc_mod.AXENGINE_MANIFEST)
        mock_activate.assert_called_once_with(mc_mod.AXENGINE_MANIFEST)
        self.assertIn("mobileclip2_s2_image_encoder.axmodel", created_s[0].model_path)
        self.assertIn("mobileclip2_s2_text_encoder.axmodel", created_s[1].model_path)
        self.assertEqual(emb_s(["a cat"], embedding_type="text")[0].shape, (768,))

        emb_l, created_l, _, _ = self._build_embedding("large")
        self.assertIn("mobileclip2_s4_image_encoder.axmodel", created_l[0].model_path)
        self.assertIn("mobileclip2_s4_text_encoder.axmodel", created_l[1].model_path)
        out_l = emb_l(["a cat"], embedding_type="text")[0]
        self.assertEqual(out_l.shape, (768,))
        self.assertAlmostEqual(float(np.linalg.norm(out_l)), 1.0, places=5)

    def test_dynamic_text_batch_sizes(self):
        # Batch=1 model
        emb1, created1, _, _ = self._build_embedding(text_batch=1)
        self.assertEqual(emb1.text_batch_size, 1)
        r3 = emb1(["cat", "car", "dog"], embedding_type="text")
        self.assertEqual(len(r3), 3)
        self.assertEqual(len(created1[1].calls), 3)

        # Batch=3 model (7 texts -> 3 calls: 3 + 3 + 1 zero-padded)
        emb3, created3, _, _ = self._build_embedding(text_batch=3)
        self.assertEqual(emb3.text_batch_size, 3)
        r7 = emb3([f"query {i}" for i in range(7)], embedding_type="text")
        self.assertEqual(len(r7), 7)
        self.assertEqual(len(created3[1].calls), 3)
        self.assertTrue(np.all(created3[1].calls[2][1:] == 0))

        # Dynamic string batch dim falls back to 1
        emb_dyn, created_dyn, _, _ = self._build_embedding(text_batch="batch")
        self.assertEqual(emb_dyn.text_batch_size, 1)
        r2 = emb_dyn(["cat", "car"], embedding_type="text")
        self.assertEqual(len(r2), 2)
        self.assertEqual(len(created_dyn[1].calls), 2)

    def test_missing_axcl_provider_fails_before_download(self):
        empty_cache = tempfile.TemporaryDirectory()
        self.addCleanup(empty_cache.cleanup)
        fake_mod = types.ModuleType("axengine")
        fake_mod.get_available_providers = lambda: ["CPUExecutionProvider"]
        fake_mod.InferenceSession = MagicMock()

        with (
            patch.object(mc_mod, "MODEL_CACHE_DIR", empty_cache.name),
            patch.object(mc_mod, "ensure_installed"),
            patch.object(mc_mod, "activate"),
            patch.object(mc_mod, "ModelDownloader") as mock_dl,
            patch.dict(sys.modules, {"axengine": fake_mod}),
            self.assertRaises(RuntimeError) as ctx,
        ):
            mc_mod.AXEngineMobileCLIP2Embedding(requestor=self.requestor)

        self.assertIn("AXCLRTExecutionProvider", str(ctx.exception))
        mock_dl.assert_not_called()

    def test_image_preprocessing_aspect_ratios_and_formats(self):
        emb, _, _, _ = self._build_embedding()
        wide = Image.new("RGB", (640, 360), color=(255, 128, 0))
        buf = io.BytesIO()
        wide.save(buf, format="JPEG")
        t_wide = emb._preprocess_image(buf.getvalue())
        self.assertEqual(t_wide.shape, (1, 3, 256, 256))
        self.assertEqual(t_wide.dtype, np.float32)
        self.assertGreaterEqual(float(t_wide.min()), 0.0)
        self.assertLessEqual(float(t_wide.max()), 1.0)
        self.assertGreater(float(t_wide[0, 0].mean()), 0.9)

        tall = Image.new("L", (100, 300), color=128)
        self.assertEqual(emb._preprocess_image(tall).shape, (1, 3, 256, 256))

        arr = np.full((200, 200, 3), 64, dtype=np.uint8)
        t_arr = emb._preprocess_image(arr)
        self.assertAlmostEqual(float(t_arr.mean()), 64.0 / 255.0, places=3)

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
