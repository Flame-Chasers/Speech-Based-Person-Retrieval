"""Evaluate Pro-SPA on the Speech-PEDES test set from the pre-extracted ISA features.

ISA ranks the whole gallery by global cosine similarity; LSSA scores the ISA
Top-K candidates; DGSC fuses the two scores and re-ranks the Top-K.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from models.dgsc import RetrievalMetrics, dgsc_rerank, outside_candidates
from models.lssa import LSSA
from utils import FeatureSet, load_config


@torch.inference_mode()
def lssa_scores(model, speech, images, pair_batch: int) -> torch.Tensor:
    """LSSA scores of one speech query ([1, 32, D]) against K candidate images ([K, 64, D])."""
    speech_mask = torch.ones(speech.shape[:2], dtype=torch.bool, device=speech.device)
    image_mask = torch.ones(images.shape[:2], dtype=torch.bool, device=images.device)
    scores = []
    for start in range(0, len(images), pair_batch):
        end = min(len(images), start + pair_batch)
        scores.append(model(speech.expand(end - start, -1, -1), images[start:end],
                            speech_mask.expand(end - start, -1), image_mask[start:end]).float())
    return torch.cat(scores)


@torch.inference_mode()
def evaluate(model, queries: FeatureSet, gallery: FeatureSet, candidates: np.ndarray, device, cfg,
             limit: int | None = None):
    gallery_global = F.normalize(torch.from_numpy(np.array(gallery.embeddings)).float().to(device), dim=-1)
    metrics = {"ISA": RetrievalMetrics(), "LSSA": RetrievalMetrics(), "Pro-SPA": RetrievalMetrics()}
    rankings = []
    num_queries = len(queries) if limit is None else min(limit, len(queries))
    for q in range(num_queries):
        query_global = F.normalize(torch.from_numpy(np.array(queries.embeddings[q])).float().to(device), dim=-1)
        global_scores = query_global @ gallery_global.T
        global_order = torch.argsort(global_scores, descending=True)
        top = torch.from_numpy(np.array(candidates[q, :cfg["top_k"]])).long().to(device)

        speech = torch.from_numpy(np.asarray(queries.tokens[q], dtype=np.float32))[None].to(device)
        images = torch.from_numpy(np.stack([np.asarray(gallery.tokens[i], dtype=np.float32)
                                            for i in top.cpu().numpy()])).to(device)
        local = lssa_scores(model, speech, images, cfg["pair_batch_size"])

        pid = int(queries.pids[q])
        final = dgsc_rerank(global_scores, top, local, beta=cfg["beta"], global_order=global_order)
        metrics["ISA"].add(global_order, pid, gallery.pids)
        metrics["LSSA"].add(torch.cat((top[torch.argsort(local, descending=True)],
                                       outside_candidates(global_order, top))), pid, gallery.pids)
        metrics["Pro-SPA"].add(final, pid, gallery.pids)
        rankings.append({"query_id": queries.ids[q], "top10": [gallery.ids[i] for i in final[:10].tolist()]})
        if (q + 1) % 1000 == 0:
            print(f"{q + 1}/{num_queries} queries", flush=True)
    return {name: metric.result() for name, metric in metrics.items()}, rankings


def load_lssa(path: str | Path, cfg: dict, device) -> LSSA:
    model = LSSA(hidden_dim=cfg["hidden_dim"], num_heads=cfg["num_heads"],
                 dropout=cfg["dropout"], temperature=cfg["temperature"])
    path = Path(path)
    state = load_file(str(path)) if path.suffix == ".safetensors" else torch.load(path, map_location="cpu")["model"]
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def main() -> None:
    config, _ = load_config(__doc__.splitlines()[0])
    paths, cfg = config["paths"], config["eval"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    queries = FeatureSet(paths["feature_dir"], "test", "speech")
    gallery = FeatureSet(paths["feature_dir"], "test", "image")
    candidates = np.load(Path(paths["feature_dir"]) / "test_top200.npy", mmap_mode="r")
    model = load_lssa(paths["lssa_checkpoint"], config["lssa"], device)

    results, rankings = evaluate(model, queries, gallery, candidates, device, cfg)
    print(f"{len(queries)} queries, {len(gallery)} gallery images, LSSA on the ISA Top-{cfg['top_k']}")
    print(f"{'':10s}{'R@1':>8s}{'R@5':>8s}{'R@10':>8s}{'mAP':>8s}")
    for name, values in results.items():
        print(f"{name:10s}" + "".join(f"{values[key]:8.2f}" for key in ("R1", "R5", "R10", "mAP")))
    output = Path(paths["output_dir"]) / "eval"
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (output / "rankings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rankings), encoding="utf-8")


if __name__ == "__main__":
    main()
