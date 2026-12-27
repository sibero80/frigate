"""AXEngine MobileCLIP2-S2 semantic search embedding backend.

Runs both vision and text encoders on AXERA AX650N/AX8850N NPUs via axengine.
Outputs L2-normalized 512-dim embeddings zero-padded to 768-dim float32 to match
Frigate's sqlite-vec FLOAT[768] cosine tables with identical cosine distance.
"""

from __future__ import annotations

import gzip
import html
import io
import logging
import os
import threading
from functools import lru_cache
from typing import Any

import numpy as np
import regex as re
from PIL import Image

from frigate.comms.inter_process import InterProcessRequestor
from frigate.const import MODEL_CACHE_DIR, UPDATE_MODEL_STATE
from frigate.detectors.plugins.axengine import AXENGINE_MANIFEST
from frigate.embeddings.onnx.base_embedding import BaseEmbedding
from frigate.types import ModelStatusTypesEnum
from frigate.util.downloader import ModelDownloader
from frigate.util.runtime_deps import activate, ensure_installed

logger = logging.getLogger(__name__)

MODEL_NAME = "AXERA-TECH/MobileCLIP"
VISION_MODEL_FILE = "mobileclip2_s2_image_encoder.axmodel"
TEXT_MODEL_FILE = "mobileclip2_s2_text_encoder.axmodel"
BPE_VOCAB_FILE = "bpe_simple_vocab_16e6.txt.gz"

_IMAGE_SIZE = 256
_CONTEXT_LENGTH = 77
_TEXT_BATCH_SIZE = 3
_OUTPUT_DIM = 768


@lru_cache(maxsize=1)
def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    if len(word) < 2:
        return pairs
    prev = word[0]
    for ch in word[1:]:
        pairs.add((prev, ch))
        prev = ch
    return pairs


def _clean_text(text: str) -> str:
    text = html.unescape(html.unescape(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


class ClipSimpleTokenizer:
    """Pure-Python OpenAI CLIP BPE tokenizer without torch or ftfy."""

    def __init__(self, bpe_path: str):
        self.byte_encoder = _bytes_to_unicode()
        with gzip.open(bpe_path, "rt", encoding="utf-8") as f:
            merges = f.read().split("\n")
        merges = merges[1 : 49152 - 256 - 2 + 1]
        merge_tuples = [
            (parts[0], parts[1]) for m in merges if len(parts := m.split()) == 2
        ]

        vocab = list(_bytes_to_unicode().values())
        vocab = vocab + [v + "</w>" for v in vocab]
        for a, b in merge_tuples:
            vocab.append(a + b)
        vocab.extend(["<|startoftext|>", "<|endoftext|>"])

        self.encoder: dict[str, int] = dict(zip(vocab, range(len(vocab))))
        self.bpe_ranks: dict[tuple[str, str], int] = dict(
            zip(merge_tuples, range(len(merge_tuples)))
        )
        self.cache: dict[str, str] = {
            "<|startoftext|>": "<|startoftext|>",
            "<|endoftext|>": "<|endoftext|>",
        }
        self.pat = re.compile(
            r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""",
            re.IGNORECASE,
        )
        self.sot_id = self.encoder["<|startoftext|>"]
        self.eot_id = self.encoder["<|endoftext|>"]

    def _bpe(self, token: str) -> str:
        cached = self.cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = _get_pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: list[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        result = " ".join(word)
        self.cache[token] = result
        return result

    def encode_to_array(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), _CONTEXT_LENGTH), dtype=np.int32)
        for row_idx, text in enumerate(texts):
            cleaned = _clean_text(str(text))
            bpe_tokens: list[int] = [self.sot_id]
            for tok in re.findall(self.pat, cleaned):
                encoded = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
                for bpe_tok in self._bpe(encoded).split(" "):
                    bpe_tokens.append(self.encoder[bpe_tok])
            bpe_tokens.append(self.eot_id)
            if len(bpe_tokens) > _CONTEXT_LENGTH:
                bpe_tokens = bpe_tokens[:_CONTEXT_LENGTH]
                bpe_tokens[-1] = self.eot_id
            out[row_idx, : len(bpe_tokens)] = bpe_tokens
        return out


def l2_normalize_and_pad(arr: np.ndarray, output_dim: int = _OUTPUT_DIM) -> np.ndarray:
    """L2-normalize embeddings first, then zero-pad to output_dim float32."""
    arr = np.asarray(arr, dtype=np.float32)
    norms = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
    normed = arr / norms
    if normed.shape[-1] == output_dim:
        return normed
    if normed.shape[-1] > output_dim:
        return normed[..., :output_dim]
    padded = np.zeros(normed.shape[:-1] + (output_dim,), dtype=np.float32)
    padded[..., : normed.shape[-1]] = normed
    return padded


class AXEngineMobileCLIP2Embedding(BaseEmbedding):
    """MobileCLIP2-S2 vision and text encoder running on AXERA AX650N/AX8850N NPUs."""

    def __init__(
        self,
        requestor: InterProcessRequestor,
        embedding_type: str | None = None,
    ):
        hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
        download_urls = {
            VISION_MODEL_FILE: (
                f"{hf_endpoint}/{MODEL_NAME}/resolve/main/mobileclip2_s2/AX650/{VISION_MODEL_FILE}"
            ),
            TEXT_MODEL_FILE: (
                f"{hf_endpoint}/{MODEL_NAME}/resolve/main/mobileclip2_s2/AX650/{TEXT_MODEL_FILE}"
            ),
            BPE_VOCAB_FILE: f"{hf_endpoint}/{MODEL_NAME}/resolve/main/{BPE_VOCAB_FILE}",
        }
        super().__init__(
            model_name=MODEL_NAME,
            model_file=VISION_MODEL_FILE,
            download_urls=download_urls,
        )
        self.requestor = requestor
        self.embedding_type = embedding_type
        self.download_path = os.path.join(MODEL_CACHE_DIR, self.model_name)
        self.tokenizer: ClipSimpleTokenizer | None = None
        self.vision_session: Any = None
        self.text_session: Any = None
        self.vision_input_name = "image"
        self.text_input_name = "text"
        self._call_lock = threading.Lock()

        file_names = list(self.download_urls.keys())
        if not all(
            os.path.exists(os.path.join(self.download_path, n)) for n in file_names
        ):
            logger.debug("Starting model download for %s", self.model_name)
            self.downloader = ModelDownloader(
                model_name=self.model_name,
                download_path=self.download_path,
                file_names=file_names,
                download_func=self._download_model,
            )
            self.downloader.ensure_model_files()
            self._load_model_and_utils()
        else:
            self.downloader = None
            ModelDownloader.mark_files_state(
                self.requestor,
                self.model_name,
                file_names,
                ModelStatusTypesEnum.downloaded,
            )
            self._load_model_and_utils()
            logger.debug("Models are already downloaded for %s", self.model_name)

    def _download_model(self, path: str) -> None:
        file_name = os.path.basename(path)
        try:
            if file_name in self.download_urls:
                ModelDownloader.download_from_url(self.download_urls[file_name], path)
            self.requestor.send_data(
                UPDATE_MODEL_STATE,
                {
                    "model": f"{self.model_name}-{file_name}",
                    "state": ModelStatusTypesEnum.downloaded,
                },
            )
        except Exception:
            self.requestor.send_data(
                UPDATE_MODEL_STATE,
                {
                    "model": f"{self.model_name}-{file_name}",
                    "state": ModelStatusTypesEnum.error,
                },
            )
            raise

    def _load_model_and_utils(self) -> None:
        if self.vision_session is not None and self.text_session is not None:
            return

        if self.downloader:
            self.downloader.wait_for_download()

        ensure_installed(AXENGINE_MANIFEST)
        activate(AXENGINE_MANIFEST)

        try:
            import axengine as axe
        except ModuleNotFoundError:
            raise ImportError(
                "AXEngine is not installed; check startup logs for runtime dependency errors"
            ) from None

        vision_path = os.path.join(self.download_path, VISION_MODEL_FILE)
        text_path = os.path.join(self.download_path, TEXT_MODEL_FILE)
        bpe_path = os.path.join(self.download_path, BPE_VOCAB_FILE)

        self.tokenizer = ClipSimpleTokenizer(bpe_path)
        logger.info("Loading AXEngine MobileCLIP2-S2 vision encoder: %s", vision_path)
        self.vision_session = axe.InferenceSession(vision_path)
        vis_inputs = self.vision_session.get_inputs()
        self.vision_input_name = vis_inputs[0].name if vis_inputs else "image"

        logger.info("Loading AXEngine MobileCLIP2-S2 text encoder: %s", text_path)
        self.text_session = axe.InferenceSession(text_path)
        txt_inputs = self.text_session.get_inputs()
        self.text_input_name = txt_inputs[0].name if txt_inputs else "text"

        logger.info(
            "AXEngine MobileCLIP2-S2 ready (vision_in=%s, text_in=%s, out_dim=%d)",
            self.vision_input_name,
            self.text_input_name,
            _OUTPUT_DIM,
        )

    def _preprocess_image(
        self, image_data: bytes | Image.Image | np.ndarray | str
    ) -> np.ndarray:
        """Resize shortest side to 256, center-crop 256x256, scale to [0, 1] CHW float32."""
        if isinstance(image_data, (bytes, bytearray)):
            image = Image.open(io.BytesIO(image_data))
        elif isinstance(image_data, Image.Image):
            image = image_data
        else:
            image = self._process_image(image_data, output="RGB")

        if image.mode != "RGB":
            image = image.convert("RGB")

        w, h = image.size
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid image dimensions: {w}x{h}")

        if w < h:
            new_w = _IMAGE_SIZE
            new_h = max(_IMAGE_SIZE, int(round(h * (_IMAGE_SIZE / w))))
        else:
            new_h = _IMAGE_SIZE
            new_w = max(_IMAGE_SIZE, int(round(w * (_IMAGE_SIZE / h))))
        image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)

        left = (new_w - _IMAGE_SIZE) // 2
        top = (new_h - _IMAGE_SIZE) // 2
        image = image.crop((left, top, left + _IMAGE_SIZE, top + _IMAGE_SIZE))

        arr = np.asarray(image, dtype=np.float32) * (1.0 / 255.0)
        arr = np.transpose(arr, (2, 0, 1))
        return np.ascontiguousarray(arr[np.newaxis, ...], dtype=np.float32)

    def _preprocess_inputs(self, raw_inputs: Any) -> Any:
        if not isinstance(raw_inputs, list):
            raw_inputs = [raw_inputs]
        if self.embedding_type == "text":
            assert self.tokenizer is not None
            return self.tokenizer.encode_to_array(raw_inputs)
        if self.embedding_type == "vision":
            return [self._preprocess_image(img) for img in raw_inputs]
        raise ValueError(
            f"Invalid embedding_type: {self.embedding_type}. Must be 'text' or 'vision'."
        )

    def _run_text(self, token_ids: np.ndarray) -> np.ndarray:
        """Run fixed-batch-3 text encoder by chunking and zero-padding tail rows."""
        n = token_ids.shape[0]
        chunks: list[np.ndarray] = []
        for start in range(0, n, _TEXT_BATCH_SIZE):
            sub = token_ids[start : start + _TEXT_BATCH_SIZE]
            count = sub.shape[0]
            if count < _TEXT_BATCH_SIZE:
                batch = np.zeros((_TEXT_BATCH_SIZE, _CONTEXT_LENGTH), dtype=np.int32)
                batch[:count] = sub
            else:
                batch = np.ascontiguousarray(sub, dtype=np.int32)
            out = self.text_session.run(None, {self.text_input_name: batch})[0]
            chunks.append(out[:count])
        return np.concatenate(chunks, axis=0)

    def _run_vision(self, tensors: list[np.ndarray]) -> np.ndarray:
        outs = [
            self.vision_session.run(None, {self.vision_input_name: t})[0]
            for t in tensors
        ]
        return np.concatenate(outs, axis=0)

    def _postprocess_outputs(self, outputs: Any) -> np.ndarray:
        return l2_normalize_and_pad(outputs, _OUTPUT_DIM)

    def __call__(
        self,
        inputs: list[str] | list[Image.Image] | list[bytes] | str | Image.Image | bytes,
        embedding_type: str | None = None,
    ) -> list[np.ndarray]:
        with self._call_lock:
            if embedding_type is not None:
                self.embedding_type = embedding_type
            if not self.embedding_type:
                raise ValueError(
                    "embedding_type must be specified either in __init__ or __call__"
                )

            self._load_model_and_utils()
            processed = self._preprocess_inputs(inputs)

            if self.embedding_type == "text":
                raw_emb = self._run_text(processed)
            elif self.embedding_type == "vision":
                raw_emb = self._run_vision(processed)
            else:
                raise ValueError(f"Invalid embedding_type: {self.embedding_type}")

            embeddings = self._postprocess_outputs(raw_emb)
            return [embeddings[i] for i in range(embeddings.shape[0])]
