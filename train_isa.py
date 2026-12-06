"""Train ISA (stage 1): LoRA + global head on WAVE-7B with the identity-aware contrastive loss.

Launch with torchrun (see shell/train_isa.sh). The contrastive batch is gathered
over all GPUs: per_device_train_batch_size x num_gpus speech-image pairs
(4 x 8 = 32 in the paper); gradient accumulation does not add negatives.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.nn import functional as dist_nn
from transformers import Trainer, TrainingArguments, set_seed

from data.speech_pedes import PairCollator, PairDataset, SpeechPEDES, load_processor, model_inputs
from models.isa import build_isa, identity_contrastive_loss
from utils import load_config


class ISATrainer(Trainer):
    def __init__(self, *args, temperature: float, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.temperature = temperature
        # The loss is already a mean over anchors; keep the default accumulation scaling.
        self.model_accepts_loss_kwargs = False

    @staticmethod
    def _gather(tensor: torch.Tensor, differentiable: bool) -> torch.Tensor:
        if not (dist.is_available() and dist.is_initialized()):
            return tensor
        if differentiable:
            return torch.cat(tuple(dist_nn.all_gather(tensor.contiguous())), dim=0)
        gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, tensor)
        return torch.cat(gathered, dim=0)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**model_inputs(inputs), pred_embeds=True)
        speech, image = outputs.mllm_embeds, outputs.text_embeds  # speech query / paired image embeddings
        pids = inputs["pids"].to(speech.device)
        loss = identity_contrastive_loss(
            speech, image, pids, pids,
            speech_bank=self._gather(speech, True), image_bank=self._gather(image, True),
            speech_bank_pids=self._gather(pids, False), image_bank_pids=self._gather(pids, False),
            temperature=self.temperature,
        )
        return (loss, outputs) if return_outputs else loss


def main() -> None:
    config, _ = load_config(__doc__.splitlines()[0])
    paths, cfg = config["paths"], config["isa"]
    set_seed(cfg["seed"])
    args = TrainingArguments(
        output_dir=str(Path(paths["output_dir"]) / "isa"),
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        num_train_epochs=cfg["num_train_epochs"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        warmup_ratio=cfg["warmup_ratio"],
        weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"],
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        dataloader_num_workers=cfg["num_workers"],
        dataloader_drop_last=True,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        label_names=[],
        eval_strategy="no",
        save_strategy="epoch",
        save_total_limit=cfg["save_total_limit"],
        logging_steps=cfg["logging_steps"],
        report_to=cfg["report_to"],
    )
    processor = load_processor(paths["base_model"])
    model = build_isa(
        paths["base_model"], trainable=True,
        lora_rank=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        temperature=cfg["temperature"], attn_implementation=cfg["attn_implementation"],
    )
    trainer = ISATrainer(
        model=model,
        args=args,
        train_dataset=PairDataset(SpeechPEDES(paths["dataset_root"], "train")),
        data_collator=PairCollator(processor),
        processing_class=processor,
        temperature=cfg["temperature"],
    )
    trainer.train()
    trainer.save_state()


if __name__ == "__main__":
    main()
