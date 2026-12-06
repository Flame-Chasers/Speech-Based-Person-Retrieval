"""Dual-Granularity Score Calibration (DGSC) and retrieval metrics."""

from __future__ import annotations

import numpy as np
import torch


def standardize(scores: torch.Tensor) -> torch.Tensor:
    return (scores - scores.mean()) / scores.std(unbiased=False).clamp_min(1e-6)


def outside_candidates(global_order: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    """Gallery indices that are not candidates, in ISA order."""
    in_candidates = torch.zeros(len(global_order), dtype=torch.bool, device=global_order.device)
    in_candidates[candidates] = True
    return global_order[~in_candidates[global_order]]


def dgsc_rerank(global_scores: torch.Tensor, candidates: torch.Tensor, local_scores: torch.Tensor,
                beta: float = 1.0, global_order: torch.Tensor | None = None) -> torch.Tensor:
    """Final gallery ranking of one query.

    global_scores: ISA cosine scores over the whole gallery, [N].
    candidates:    gallery indices of the ISA Top-K, [K].
    local_scores:  LSSA scores of the K candidates, [K].
    Both scores are z-normalised over the K candidates and added; the K
    candidates are re-ranked by the fused score and the rest of the gallery
    keeps its ISA order.
    """
    if global_order is None:
        global_order = torch.argsort(global_scores, descending=True)
    fused = standardize(global_scores[candidates]) + beta * standardize(local_scores)
    return torch.cat((candidates[torch.argsort(fused, descending=True)], outside_candidates(global_order, candidates)))


class RetrievalMetrics:
    """Rank-1/5/10 and mAP of identity retrieval, accumulated query by query."""

    def __init__(self) -> None:
        self.count = 0
        self.sums = {"R1": 0.0, "R5": 0.0, "R10": 0.0, "mAP": 0.0}

    def add(self, ranking: torch.Tensor, pid: int, gallery_pids: np.ndarray) -> None:
        matches = gallery_pids[ranking.detach().cpu().numpy()] == pid
        hits = np.flatnonzero(matches)
        self.count += 1
        self.sums["R1"] += float(matches[:1].any())
        self.sums["R5"] += float(matches[:5].any())
        self.sums["R10"] += float(matches[:10].any())
        self.sums["mAP"] += float(np.mean([(i + 1) / (rank + 1) for i, rank in enumerate(hits)])) if len(hits) else 0.0

    def result(self) -> dict[str, float]:
        return {key: 100.0 * value / max(self.count, 1) for key, value in self.sums.items()}
