"""Speech-PEDES annotations, datasets and WAVE input collators.

Expected layout of ``dataset_root``::

    dataset_root/
    ├── CUHK-PEDES/imgs/...          # official CUHK-PEDES images
    └── Speech-PEDES/
        ├── train.json
        ├── test.json
        └── audio/{train,test}/*.wav

Each JSON entry is one spoken query paired with one image::

    {"query_id": "test:568126", "split": "test", "pid": 12004,
     "audio_path": "audio/test/568126.wav", "image_path": "train_query/p8848_s17661.jpg"}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from models.wave.processing_qwen2_5_omni import Qwen2_5OmniProcessor

SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 300
MIN_AUDIO_SECONDS = 1
SPEECH_PROMPT = "Represent the visible appearance of the pedestrian described in the speech."
IMAGE_PROMPT = "Represent the visible appearance of the pedestrian in the image."
# Keys that describe a sample but are not model inputs.
METADATA_KEYS = ("pids", "query_ids", "image_paths")


class SpeechPEDES:
    """One split of Speech-PEDES: speech queries and the image gallery."""

    def __init__(self, dataset_root: str | Path, split: str) -> None:
        root = Path(dataset_root)
        entries = json.loads((root / "Speech-PEDES" / f"{split}.json").read_text(encoding="utf-8"))
        audio_root = root / "Speech-PEDES"
        image_root = root / "CUHK-PEDES" / "imgs"
        self.split = split
        self.queries = [
            {
                "query_id": entry["query_id"],
                "pid": int(entry["pid"]),
                "audio_path": audio_root / entry["audio_path"],
                "image_path": image_root / entry["image_path"],
            }
            for entry in entries
        ]
        # Gallery: every distinct image of the split, ordered by (pid, image path).
        images = {(int(entry["pid"]), entry["image_path"]) for entry in entries}
        self.gallery = [
            {"pid": pid, "image_path": image_root / path, "image_id": path}
            for pid, path in sorted(images)
        ]
        gallery_index = {item["image_path"]: index for index, item in enumerate(self.gallery)}
        # Index of the paired gallery image of every query.
        self.paired_image = np.asarray(
            [gallery_index[query["image_path"]] for query in self.queries], dtype=np.int64
        )


class PairDataset(Dataset):
    """Speech query + paired image (ISA training)."""

    def __init__(self, data: SpeechPEDES) -> None:
        self.items = data.queries

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.items[index]


class QueryDataset(PairDataset):
    """Speech queries only (evaluation / feature extraction)."""


class GalleryDataset(Dataset):
    """Unique gallery images (evaluation / feature extraction)."""

    def __init__(self, data: SpeechPEDES) -> None:
        self.items = data.gallery

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.items[index]


def load_processor(base_model: str | Path) -> Qwen2_5OmniProcessor:
    processor = Qwen2_5OmniProcessor.from_pretrained(str(base_model))
    processor.tokenizer.padding_side = "left"
    return processor


def model_inputs(batch: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in batch.items() if key not in METADATA_KEYS}


# ---------------------------------------------------------------------------
# Media processing
# ---------------------------------------------------------------------------
def _read_audio(path: Path) -> list[np.ndarray]:
    """Mono 16 kHz waveform split into segments of at most 300 s (at least 1 s)."""
    waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1, dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        import torchaudio.functional as audio_functional

        tensor = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
        waveform = audio_functional.resample(tensor, int(sample_rate), SAMPLE_RATE).numpy()
    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    max_samples, min_samples = SAMPLE_RATE * MAX_AUDIO_SECONDS, SAMPLE_RATE * MIN_AUDIO_SECONDS
    segments = []
    for start in range(0, waveform.size, max_samples):
        segment = np.ascontiguousarray(waveform[start:start + max_samples], dtype=np.float32)
        if segment.size < min_samples:
            segment = np.pad(segment, (0, min_samples - segment.size)).astype(np.float32, copy=False)
        segments.append(segment)
    return segments


def _process_audio(path: Path, processor: Any) -> tuple[torch.Tensor, torch.Tensor, int]:
    features, masks, num_tokens = [], [], 0
    for segment in _read_audio(path):
        processed = processor.feature_extractor(
            segment, sampling_rate=SAMPLE_RATE, padding="max_length",
            return_attention_mask=True, return_tensors="pt",
        )
        mask = processed["attention_mask"].to(torch.int64)
        # Number of audio tokens produced by the audio encoder for this segment.
        input_lengths = (mask.sum(dim=-1) - 1) // 2 + 1
        num_tokens += int(((input_lengths - 2) // 2 + 1).item())
        features.append(processed["input_features"])
        masks.append(mask)
    return torch.cat(features, dim=0), torch.cat(masks, dim=0), num_tokens


def _process_image(path: Path, processor: Any, image_size: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        width, height = image.size
        if width < 28 or height < 28:
            pad_w, pad_h = max(0, 28 - width), max(0, 28 - height)
            image = ImageOps.expand(
                image, border=(pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2), fill=(0, 0, 0)
            )
        if image_size is not None:
            image = image.resize((image_size, image_size), Image.Resampling.BICUBIC)
        processed = processor.image_processor.preprocess(image, return_tensors="pt")
    return processed["pixel_values"], processed["image_grid_thw"].to(torch.int64).reshape(1, 3)


def _prompt_template(processor: Any, modality: str, prompt: str) -> str:
    conversation = [{"role": "user", "content": [{"type": modality}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(conversation, add_generation_prompt=False, tokenize=False)
    if not isinstance(text, str):
        text = text[0]
    # Drop the default system prompt; the sequence ends with <|im_end|>, whose
    # hidden states are read out by the global head.
    return text.split("<|im_start|>user\n")[-1].strip()


def _expand_modal_tokens(processor: Any, text: str, audio_tokens: int | None = None,
                         image_grid_thw: torch.Tensor | None = None) -> str:
    return processor.replace_multimodal_special_tokens(
        [text],
        iter([audio_tokens]) if audio_tokens is not None else iter([]),
        iter(image_grid_thw) if image_grid_thw is not None else iter([]),
        iter([]),
        video_second_per_grid=iter([]),
        use_audio_in_video=False,
        position_id_per_seconds=25,
        seconds_per_chunk=None,
    )[0]


def _left_pad(sequences: Sequence[torch.Tensor], pad_token_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    length = max(sequence.numel() for sequence in sequences)
    input_ids = torch.full((len(sequences), length), int(pad_token_id), dtype=torch.int64)
    attention_mask = torch.zeros_like(input_ids)
    for row, sequence in enumerate(sequences):
        input_ids[row, -sequence.numel():] = sequence
        attention_mask[row, -sequence.numel():] = 1
    return input_ids, attention_mask


# ---------------------------------------------------------------------------
# Collators
# ---------------------------------------------------------------------------
@dataclass
class _Collator:
    processor: Any
    image_size: int | None = None  # None keeps the native resolution

    def __post_init__(self) -> None:
        self.pad_token_id = int(self.processor.tokenizer.pad_token_id)
        self.speech_template = _prompt_template(self.processor, "audio", SPEECH_PROMPT)
        self.image_template = _prompt_template(self.processor, "image", IMAGE_PROMPT)

    def _tokenize(self, text: str) -> torch.Tensor:
        return self.processor.tokenizer([text], padding=False, return_tensors="pt")["input_ids"][0].to(torch.int64)

    def speech(self, paths: Sequence[Path]) -> dict[str, torch.Tensor]:
        ids, features, masks = [], [], []
        for path in paths:
            feature, mask, num_tokens = _process_audio(Path(path), self.processor)
            ids.append(self._tokenize(_expand_modal_tokens(self.processor, self.speech_template, audio_tokens=num_tokens)))
            features.append(feature)
            masks.append(mask)
        input_ids, attention_mask = _left_pad(ids, self.pad_token_id)
        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "input_features": torch.cat(features), "feature_attention_mask": torch.cat(masks)}

    def image(self, paths: Sequence[Path]) -> dict[str, torch.Tensor]:
        ids, pixels, grids = [], [], []
        for path in paths:
            pixel_values, grid = _process_image(Path(path), self.processor, self.image_size)
            ids.append(self._tokenize(_expand_modal_tokens(self.processor, self.image_template, image_grid_thw=grid)))
            pixels.append(pixel_values)
            grids.append(grid)
        input_ids, attention_mask = _left_pad(ids, self.pad_token_id)
        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "pixel_values": torch.cat(pixels), "image_grid_thw": torch.cat(grids)}


class PairCollator(_Collator):
    """Speech query as the main input, paired image as the ``pos_*`` input."""

    def __call__(self, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        batch = self.speech([item["audio_path"] for item in items])
        image = self.image([item["image_path"] for item in items])
        batch.update({f"pos_{key}": value for key, value in image.items()})
        batch["types"] = ["retrieval"] * len(items)
        batch["pids"] = torch.tensor([item["pid"] for item in items], dtype=torch.int64)
        batch["query_ids"] = [item["query_id"] for item in items]
        return batch


class SpeechCollator(_Collator):
    def __call__(self, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        batch = self.speech([item["audio_path"] for item in items])
        batch["types"] = ["retrieval"] * len(items)
        batch["pids"] = torch.tensor([item["pid"] for item in items], dtype=torch.int64)
        batch["query_ids"] = [item["query_id"] for item in items]
        return batch


class ImageCollator(_Collator):
    def __call__(self, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        batch = self.image([item["image_path"] for item in items])
        batch["types"] = ["retrieval"] * len(items)
        batch["pids"] = torch.tensor([item["pid"] for item in items], dtype=torch.int64)
        batch["image_paths"] = [item["image_id"] for item in items]
        return batch
