"""Identity-aware Speech Adaptation (ISA).

WAVE-7B with LoRA on the q/k/v projections of all LLM layers and a trainable
global head (``classify_linear``). The global head maps the concatenated
last-token states of all LLM layers to one embedding per speech query or image.
ISA is trained with an identity-aware contrastive loss: every sample in the
(gathered) batch that shares the anchor's identity is a positive.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

from models.wave.configuration_qwen2_5_omni import Qwen2_5OmniThinkerConfig
from models.wave.modeling_qwen2_5_omni import Qwen2_5OmniThinkerForConditionalGeneration

LORA_TARGETS = r"model\.layers\.(\d+)\.self_attn\.(q|k|v)_proj"
GLOBAL_HEAD = "classify_linear"


def build_isa(
    base_model: str | Path,
    adapter: str | Path | None = None,
    *,
    trainable: bool = False,
    lora_rank: int = 128,
    lora_alpha: int = 256,
    lora_dropout: float = 0.05,
    temperature: float = 0.01,
    attn_implementation: str = "flash_attention_2",
    torch_dtype: torch.dtype = torch.bfloat16,
) -> torch.nn.Module:
    """Load WAVE-7B and attach a new (``adapter=None``) or released ISA adapter."""
    config = Qwen2_5OmniThinkerConfig.from_pretrained(str(base_model))
    # BEATs is disabled: speech goes through the Whisper-style audio encoder only.
    config.audio_config.beats_path = "No"
    config.audio_config.beats_cfg = None
    config.audio_config.beats_only = False
    config.beats_only = False
    # Global head on the [EOS] states of all LLM layers.
    config.train_classify = True
    config.classify_type = "all_layer"
    config.sim_temperature = temperature
    config.use_cache = False
    config.text_config.use_cache = False

    model, info = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        str(base_model), config=config, torch_dtype=torch_dtype,
        attn_implementation=attn_implementation, low_cpu_mem_usage=True, output_loading_info=True,
    )
    unexpected = [key for key in info["unexpected_keys"] if not key.startswith(("beats.", "beats_ln.", "beats_proj."))]
    if info["missing_keys"] or unexpected:
        raise RuntimeError(f"unexpected WAVE checkpoint keys: missing={info['missing_keys']} unexpected={unexpected}")
    model.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if adapter is None:
        model = get_peft_model(model, LoraConfig(
            r=lora_rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout, target_modules=LORA_TARGETS,
            bias="none", task_type="CAUSAL_LM", modules_to_save=[GLOBAL_HEAD],
        ))
    else:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    if trainable:
        model.enable_input_require_grads()
        model.train()
    else:
        model.requires_grad_(False)
        model.eval()
    return model


def thinker(model: torch.nn.Module) -> torch.nn.Module:
    return model.get_base_model() if hasattr(model, "get_base_model") else model


@torch.inference_mode()
def encode(model: torch.nn.Module, inputs: dict, device: torch.device) -> torch.Tensor:
    """L2-normalised global embeddings (float32, CPU) of one batch of speech or images."""
    inputs = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in inputs.items()}
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with autocast:
        outputs = model(**inputs, pred_embeds=True)
    return F.normalize(outputs.mllm_embeds.detach().to("cpu", torch.float32), p=2, dim=-1)


@contextmanager
def capture_token_states(model: torch.nn.Module) -> Iterator[list[torch.Tensor]]:
    """Collect the final-layer LLM hidden states of every forward pass."""
    states: list[torch.Tensor] = []

    def hook(_module, _inputs, output):
        states.append(output[0] if isinstance(output, (tuple, list)) else output.last_hidden_state)

    handle = thinker(model).model.register_forward_hook(hook)
    try:
        yield states
    finally:
        handle.remove()


def identity_contrastive_loss(
    speech: torch.Tensor,
    image: torch.Tensor,
    speech_pids: torch.Tensor,
    image_pids: torch.Tensor,
    speech_bank: torch.Tensor,
    image_bank: torch.Tensor,
    speech_bank_pids: torch.Tensor,
    image_bank_pids: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Symmetric InfoNCE where all same-identity candidates share the target mass.

    ``speech``/``image`` are the local anchors; the banks are the embeddings
    gathered from all ranks (equal to the anchors on a single GPU).
    """

    def directional(anchors, anchor_pids, bank, bank_pids):
        logits = F.normalize(anchors.float(), dim=-1) @ F.normalize(bank.float(), dim=-1).T / temperature
        positive = anchor_pids[:, None].eq(bank_pids[None, :])
        log_prob = F.log_softmax(logits, dim=-1)
        return -(log_prob.masked_fill(~positive, 0.0).sum(dim=-1) / positive.sum(dim=-1)).mean()

    speech_to_image = directional(speech, speech_pids, image_bank, image_bank_pids)
    image_to_speech = directional(image, image_pids, speech_bank, speech_bank_pids)
    return 0.5 * (speech_to_image + image_to_speech)
