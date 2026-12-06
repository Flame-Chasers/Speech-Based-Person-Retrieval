"""Train LSSA on the frozen ISA token features (torchrun, one process per GPU).

Loss: speech-to-image InfoNCE over the gathered in-batch gallery (only the
paired image is positive) plus K_h hard negatives per query, i.e. the K_h
highest-ranked images of other identities in the query's ISA Top-200.
The scores of all (query, candidate) pairs do not fit in memory at once, so the
loss gradient is computed from a no-grad scoring pass and then back-propagated
tile by tile (with the same dropout masks).
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from models.lssa import LSSA
from utils import load_config


class HardNegativeDataset(Dataset):
    def __init__(self, feature_dir: str | Path, num_negatives: int) -> None:
        root = Path(feature_dir)
        self.speech = np.load(root / "train_speech/tokens.npy", mmap_mode="r")
        self.images = np.load(root / "train_image/tokens.npy", mmap_mode="r")
        speech_pids = np.load(root / "train_speech/pids.npy")
        image_pids = np.load(root / "train_image/pids.npy")
        self.paired = np.load(root / "train_paired.npy")
        self.pids = speech_pids
        # Hard negatives: the first K_h other-identity images of the ISA Top-200.
        candidates = np.load(root / "train_top200.npy")
        valid = image_pids[candidates] != speech_pids[:, None]
        columns = np.broadcast_to(np.arange(candidates.shape[1], dtype=np.int64), candidates.shape)
        positions = np.where(valid, columns, candidates.shape[1])
        selected = np.partition(positions, num_negatives - 1, axis=1)[:, :num_negatives]
        if np.any(selected == candidates.shape[1]):
            raise ValueError("some query has fewer than K_h other-identity candidates")
        self.negatives = candidates[np.arange(len(candidates))[:, None], selected]

    def __len__(self) -> int:
        return len(self.pids)

    def __getitem__(self, index: int) -> dict[str, object]:
        return {
            "speech": np.asarray(self.speech[index]),
            "positive": np.asarray(self.images[int(self.paired[index])]),
            "hard": [np.asarray(self.images[int(i)]) for i in self.negatives[index]],
        }


def collate(rows: list[dict[str, object]]) -> dict[str, torch.Tensor]:
    speech = torch.from_numpy(np.stack([row["speech"] for row in rows], dtype=np.float32))
    positive = torch.from_numpy(np.stack([row["positive"] for row in rows], dtype=np.float32))
    hard = torch.from_numpy(np.stack([image for row in rows for image in row["hard"]], dtype=np.float32))
    return {"speech": speech, "positive": positive, "hard": hard.reshape(len(rows), -1, *hard.shape[1:])}


def _all_gather(value: torch.Tensor) -> torch.Tensor:
    values = [torch.empty_like(value) for _ in range(dist.get_world_size())]
    dist.all_gather(values, value)
    return torch.cat(values, dim=0)


def _tiles(num_queries: int, num_candidates: int, pair_batch: int):
    query_tile = max(1, pair_batch // max(1, num_candidates))
    for qs in range(0, num_queries, query_tile):
        for cs in range(0, num_candidates, pair_batch):
            yield qs, min(num_queries, qs + query_tile), cs, min(num_candidates, cs + pair_batch)


def _tile_scores(model, speech, images, qs, qe, cs, ce):
    """Scores of queries [qs, qe) against their candidates [cs, ce): speech [B, 32, D], images [B, C, 64, D]."""
    q, c = qe - qs, ce - cs
    speech_pairs = speech[qs:qe, None].expand(-1, c, -1, -1).reshape(q * c, *speech.shape[1:])
    image_pairs = images[qs:qe, cs:ce].reshape(q * c, *images.shape[2:])
    speech_mask = torch.ones(speech_pairs.shape[:2], dtype=torch.bool, device=speech.device)
    image_mask = torch.ones(image_pairs.shape[:2], dtype=torch.bool, device=speech.device)
    return model(speech_pairs, image_pairs, speech_mask, image_mask).float().reshape(q, c)


def _scores(model, speech, images, pair_batch):
    out = speech.new_empty((speech.shape[0], images.shape[1]), dtype=torch.float32)
    for qs, qe, cs, ce in _tiles(speech.shape[0], images.shape[1], pair_batch):
        out[qs:qe, cs:ce] = _tile_scores(model, speech, images, qs, qe, cs, ce)
    return out


def train_step(model, speech, gallery, hard, positive, pair_batch: int) -> float:
    """InfoNCE over [in-batch gallery | hard negatives]; returns the loss and leaves gradients in ``model``."""
    rng_state = torch.cuda.get_rng_state()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        gallery_scores = _scores(model, speech, gallery, pair_batch)
        hard_scores = _scores(model, speech, hard, pair_batch)
    all_scores = torch.cat((gallery_scores, hard_scores), dim=1)
    positive_scores = gallery_scores.masked_fill(~positive, torch.finfo(gallery_scores.dtype).min)
    loss = (torch.logsumexp(all_scores, dim=1) - torch.logsumexp(positive_scores, dim=1)).mean()
    # d loss / d score = softmax(all) - softmax(positives) (on the positives), averaged over queries.
    all_prob = torch.softmax(all_scores, dim=1)
    grad_gallery = (all_prob[:, :gallery_scores.shape[1]] - torch.softmax(positive_scores, dim=1) * positive) / speech.shape[0]
    grad_hard = all_prob[:, gallery_scores.shape[1]:] / speech.shape[0]

    torch.cuda.set_rng_state(rng_state)  # replay the dropout masks of the scoring pass
    with model.no_sync():
        for images, weights in ((gallery, grad_gallery), (hard, grad_hard)):
            for qs, qe, cs, ce in _tiles(speech.shape[0], images.shape[1], pair_batch):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    (_tile_scores(model, speech, images, qs, qe, cs, ce) * weights[qs:qe, cs:ce]).sum().backward()
    world = dist.get_world_size()
    for parameter in model.parameters():
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad.div_(world)
    return float(loss.item())


def main() -> None:
    config, _ = load_config(__doc__.splitlines()[0])
    paths, cfg = config["paths"], config["lssa"]
    rank, world, local_rank = (int(os.environ[key]) for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(hours=6))
    device = torch.device("cuda", local_rank)
    torch.manual_seed(cfg["seed"])

    dataset = HardNegativeDataset(paths["feature_dir"], cfg["hard_negatives"])
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=cfg["seed"], drop_last=True)
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], sampler=sampler, collate_fn=collate,
                        num_workers=cfg["num_workers"], drop_last=True)
    raw = LSSA(speech_input_dim=dataset.speech.shape[-1], image_input_dim=dataset.images.shape[-1],
               hidden_dim=cfg["hidden_dim"], num_heads=cfg["num_heads"], dropout=cfg["dropout"],
               temperature=cfg["temperature"]).to(device)
    model = DistributedDataParallel(raw, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(raw.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    output = Path(paths["output_dir"]) / "lssa"
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    step = 0
    for epoch in range(1, cfg["epochs"] + 1):
        sampler.set_epoch(epoch)
        model.train()
        running = 0.0
        for epoch_step, batch in enumerate(loader, start=1):
            speech = batch["speech"].to(device, non_blocking=True)
            positive = batch["positive"].to(device, non_blocking=True)
            hard = batch["hard"].to(device, non_blocking=True)
            # In-batch gallery: the paired images of all ranks; query i of rank r is paired with r * B + i.
            gallery = _all_gather(positive)
            is_positive = torch.zeros((speech.shape[0], gallery.shape[0]), dtype=torch.bool, device=device)
            local = torch.arange(speech.shape[0], device=device)
            is_positive[local, rank * speech.shape[0] + local] = True
            running += train_step(model, speech, gallery.unsqueeze(0).expand(speech.shape[0], -1, -1, -1),
                                  hard, is_positive, cfg["pair_batch_size"])
            torch.nn.utils.clip_grad_norm_(raw.parameters(), cfg["max_grad_norm"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if rank == 0 and (step == 1 or step % 20 == 0):
                print(f"epoch {epoch} step {step} loss {running / epoch_step:.4f}", flush=True)
        if rank == 0:
            torch.save({"model": raw.state_dict(), "epoch": epoch, "step": step}, output / f"epoch_{epoch:02d}.pt")
            print(f"epoch {epoch} done, mean loss {running / len(loader):.4f}", flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
