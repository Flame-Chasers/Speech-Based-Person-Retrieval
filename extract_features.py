"""Extract the frozen ISA features used by LSSA training and evaluation.

Steps (single GPU, run in order; see ``utils.py`` for the output layout):
  global      L2-normalised global embeddings of all speech queries and gallery
              images (native image resolution).
  speech      final-layer LLM states at the audio-token positions, adaptively
              average-pooled to 32 tokens.
  image       final-layer LLM states at the 64 image-token positions of the
              224x224-resized image.
  candidates  ISA Top-200 gallery candidates of every query (test: evaluation,
              train: LSSA hard negatives) and the paired image of every
              training query.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.speech_pedes import (
    GalleryDataset, ImageCollator, QueryDataset, SpeechCollator, SpeechPEDES, load_processor, model_inputs,
)
from models.isa import build_isa, capture_token_states, encode, thinker
from utils import load_config

SPLITS = ("train", "test")


def _loader(dataset, collator, batch_size: int, workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator,
                      num_workers=workers, pin_memory=True, persistent_workers=workers > 0)


def _write_index(directory: Path, pids, ids) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "pids.npy", np.asarray(pids, dtype=np.int64))
    (directory / "ids.json").write_text(json.dumps([str(i) for i in ids]) + "\n", encoding="utf-8")


def extract_global(model, processor, data: SpeechPEDES, out: Path, device, cfg) -> None:
    for modality, dataset, collator in (
        ("speech", QueryDataset(data), SpeechCollator(processor)),
        ("image", GalleryDataset(data), ImageCollator(processor)),
    ):
        embeddings = []
        for batch in _loader(dataset, collator, cfg["global_batch_size"], cfg["num_workers"]):
            embeddings.append(encode(model, model_inputs(batch), device))
        directory = out / f"{data.split}_{modality}"
        ids = [item["query_id"] for item in data.queries] if modality == "speech" else [item["image_id"] for item in data.gallery]
        _write_index(directory, [item["pid"] for item in dataset.items], ids)
        np.save(directory / "global.npy", torch.cat(embeddings).numpy().astype(np.float32))
        print(f"global {data.split}_{modality}: {len(dataset)}", flush=True)


@torch.inference_mode()
def extract_tokens(model, processor, data: SpeechPEDES, out: Path, device, cfg, modality: str) -> None:
    if modality == "speech":
        dataset, collator = QueryDataset(data), SpeechCollator(processor)
        batch_size, num_tokens, token_id = 1, cfg["speech_tokens"], thinker(model).config.audio_token_id
    else:
        dataset, collator = GalleryDataset(data), ImageCollator(processor, image_size=cfg["image_size"])
        batch_size, num_tokens, token_id = cfg["image_batch_size"], cfg["image_tokens"], thinker(model).config.image_token_id
    directory = out / f"{data.split}_{modality}"
    directory.mkdir(parents=True, exist_ok=True)
    hidden_size = thinker(model).config.text_config.hidden_size
    tokens = np.lib.format.open_memmap(directory / "tokens.npy", mode="w+", dtype=np.float16,
                                       shape=(len(dataset), num_tokens, hidden_size))
    row = 0
    for batch in _loader(dataset, collator, batch_size, cfg["num_workers"]):
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in model_inputs(batch).items()}
        with capture_token_states(model) as states:
            model(**inputs, pred_embeds=True, output_hidden_states=True, output_attentions=False)
        # Real modality tokens only (no prompt text, no left padding).
        valid = inputs["attention_mask"].bool() & inputs["input_ids"].eq(int(token_id))
        for b in range(valid.shape[0]):
            selected = states[0][b, valid[b]].float().cpu().numpy().astype(np.float16)
            if modality == "speech":
                # Variable-length speech states -> 32 tokens (temporal adaptive average pooling).
                pooled = F.adaptive_avg_pool1d(torch.from_numpy(selected.astype(np.float32)).T.unsqueeze(0), num_tokens)
                selected = pooled.squeeze(0).T.numpy().astype(np.float16)
            elif selected.shape[0] != num_tokens:
                raise RuntimeError(f"image {row}: {selected.shape[0]} tokens, expected {num_tokens}")
            tokens[row] = selected
            row += 1
        if row % 2000 < valid.shape[0]:
            print(f"tokens {data.split}_{modality}: {row}/{len(dataset)}", flush=True)
    tokens.flush()
    ids = [item["query_id"] for item in data.queries] if modality == "speech" else [item["image_id"] for item in data.gallery]
    _write_index(directory, [item["pid"] for item in dataset.items], ids)


@torch.inference_mode()
def build_candidates(out: Path, data: dict[str, SpeechPEDES], device, k: int = 200, chunk: int = 256) -> None:
    for split in SPLITS:
        queries = torch.from_numpy(np.load(out / f"{split}_speech/global.npy")).float()
        gallery = F.normalize(torch.from_numpy(np.load(out / f"{split}_image/global.npy")).float().to(device), dim=-1)
        indices = np.zeros((len(queries), min(k, len(gallery))), dtype=np.int64)
        for start in range(0, len(queries), chunk):
            query = F.normalize(queries[start:start + chunk].to(device), dim=-1)
            indices[start:start + chunk] = (query @ gallery.T).topk(k=indices.shape[1], dim=1).indices.cpu().numpy()
        np.save(out / f"{split}_top200.npy", indices)
        print(f"candidates {split}: {indices.shape}", flush=True)
    np.save(out / "train_paired.npy", data["train"].paired_image)


def main() -> None:
    config, _ = load_config(__doc__.splitlines()[0])
    paths, cfg = config["paths"], config["features"]
    out = Path(paths["feature_dir"])
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = {split: SpeechPEDES(paths["dataset_root"], split) for split in SPLITS}
    steps = cfg["steps"]

    if set(steps) - {"candidates"}:
        processor = load_processor(paths["base_model"])
        model = build_isa(paths["base_model"], paths["isa_checkpoint"],
                          attn_implementation=config["isa"]["attn_implementation"]).to(device)
        for split in SPLITS:
            if "global" in steps:
                extract_global(model, processor, data[split], out, device, cfg)
            for modality in ("speech", "image"):
                if modality in steps:
                    extract_tokens(model, processor, data[split], out, device, cfg, modality)
    if "candidates" in steps:
        build_candidates(out, data, device)


if __name__ == "__main__":
    main()
