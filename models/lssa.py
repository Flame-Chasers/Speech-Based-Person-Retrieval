"""Local Speech-Segment Alignment (LSSA).

LSSA re-scores a speech query against a candidate image from their frozen ISA
token states (32 pooled speech tokens and 64 image tokens, 3584-d each):

1. both token sets are projected to ``hidden_dim``;
2. per modality, modality self-attention (MSA) and bidirectional multimodal
   cross-attention (BMCA) run in parallel and are merged by an MLP residual;
3. bidirectional consistency aggregation (BCA): the product of the two
   cross-attention maps keeps only mutually supported speech-segment / image-
   region pairs and gives every token an evidence weight;
4. each modality is read out as masked max pooling + evidence-weighted mean of
   its refined tokens, and the local score is the cosine of the two readouts
   divided by the temperature.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CrossModalBlock(nn.Module):
    """MSA and BMCA in parallel, followed by an (ungated) MLP residual."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.condition_norm = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens, condition, token_mask, condition_mask):
        query = self.query_norm(tokens)
        condition = self.condition_norm(condition)
        self_out, _ = self.self_attention(query, query, query, key_padding_mask=~token_mask, need_weights=False)
        cross_out, cross_weights = self.cross_attention(
            query, condition, condition, key_padding_mask=~condition_mask,
            need_weights=True, average_attn_weights=True,
        )
        return tokens + self.mlp(self_out + cross_out), cross_weights


class LSSA(nn.Module):
    def __init__(
        self,
        speech_input_dim: int = 3584,
        image_input_dim: int = 3584,
        hidden_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.speech_projection = nn.Sequential(
            nn.Linear(speech_input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.image_projection = nn.Sequential(
            nn.Linear(image_input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.speech_block = CrossModalBlock(hidden_dim, num_heads, dropout)
        self.image_block = CrossModalBlock(hidden_dim, num_heads, dropout)
        self.speech_refine_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim * 4, hidden_dim)
        )
        self.image_refine_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim * 4, hidden_dim)
        )
        self.speech_refine_fc = nn.Linear(hidden_dim, hidden_dim)
        self.image_refine_fc = nn.Linear(hidden_dim, hidden_dim)
        self.temperature = float(temperature)

    @staticmethod
    def _readout(tokens, mask, refine_mlp, refine_fc, weights):
        refined = refine_mlp(tokens) + refine_fc(tokens)
        max_pooled = refined.masked_fill(~mask.unsqueeze(-1), torch.finfo(refined.dtype).min).max(dim=1).values
        weighted_mean = (refined * weights.unsqueeze(-1)).sum(dim=1)
        return F.normalize(max_pooled + weighted_mean, dim=-1)

    @staticmethod
    def _evidence_weights(evidence, mask):
        evidence = evidence.masked_fill(~mask, 0.0)
        return evidence / evidence.sum(dim=1, keepdim=True).clamp_min(1e-12)

    def forward(self, speech, image, speech_mask, image_mask):
        """Local scores (cosine / temperature) of B speech-image pairs.

        speech: [B, 32, D_s], image: [B, 64, D_v], masks: bool, True = valid token.
        """
        speech_states = self.speech_projection(speech.float())
        image_states = self.image_projection(image.float())
        speech_refined, a_sv = self.speech_block(speech_states, image_states, speech_mask, image_mask)  # [B, 32, 64]
        image_refined, a_vs = self.image_block(image_states, speech_states, image_mask, speech_mask)    # [B, 64, 32]

        # BCA: reciprocal evidence of every (speech segment, image region) pair.
        consistency = a_sv * a_vs.transpose(1, 2)
        valid_pairs = speech_mask.unsqueeze(2) & image_mask.unsqueeze(1)
        consistency = consistency.masked_fill(~valid_pairs, 0.0)
        speech_weights = self._evidence_weights(consistency.sum(dim=2), speech_mask)
        image_weights = self._evidence_weights(consistency.sum(dim=1), image_mask)

        speech_embedding = self._readout(
            speech_refined, speech_mask, self.speech_refine_mlp, self.speech_refine_fc, speech_weights
        )
        image_embedding = self._readout(
            image_refined, image_mask, self.image_refine_mlp, self.image_refine_fc, image_weights
        )
        return (speech_embedding * image_embedding).sum(dim=-1) / self.temperature
