"""
Envoltorio de SegformerForSemanticSegmentation (pre-entrenado en LoveDA)
que:
  1. Sustituye la cabeza de clasificación final de 8 clases (LoveDA) por
     9 (tus clases + Fondo/desconocido) — el resto del encoder+decoder
     conserva los pesos pre-entrenados.
  2. Inyecta el GSD del parche como parámetro auxiliar: un pequeño MLP
     lo proyecta a un vector que se SUMA (broadcast espacial) a las
     features justo antes del clasificador — el mismo punto exacto
     donde SegformerDecodeHead.forward hace
     `hidden_states = self.activation(hidden_states)` seguido de
     dropout + classifier (ver modeling_segformer.py de transformers).
  3. Usa una pérdida soft cross-entropy (las etiquetas son fracciones
     por clase, no una clase entera por píxel).

El GSD se pasa como log2(gsd) al MLP, no el valor crudo: tus GSD
(0.25, 0.5, 1.0, 2.0) son potencias de 2, así que log2 los deja en
{-2, -1, 0, 1} — un rango mucho mejor condicionado para una red pequeña
que 0.25-2.0 directamente.

Requisitos:
    pip install torch transformers
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation
from transformers.modeling_outputs import SemanticSegmenterOutput


def soft_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    """logits, soft_targets: (B, C, H, W). soft_targets debe sumar 1 en
    el eje de clase (C) para cada píxel."""
    log_probs = F.log_softmax(logits, dim=1)
    loss_per_pixel = -(soft_targets * log_probs).sum(dim=1)  # (B, H, W)
    return loss_per_pixel.mean()


class GSDAwareSegformer(nn.Module):
    def __init__(self, base_model: SegformerForSemanticSegmentation, num_classes: int, gsd_embed_dim: int = 32):
        super().__init__()
        config = base_model.config

        self.segformer = base_model.segformer       # encoder, pesos pre-entrenados intactos
        self.decode_head = base_model.decode_head    # decoder, pesos pre-entrenados intactos...

        # ...salvo el clasificador final, que se reinicializa a 9 clases
        self.decode_head.classifier = nn.Conv2d(config.decoder_hidden_size, num_classes, kernel_size=1)
        self.decode_head.config.num_labels = num_classes  # mantiene config interno coherente

        self.gsd_embed = nn.Sequential(
            nn.Linear(1, gsd_embed_dim),
            nn.ReLU(),
            nn.Linear(gsd_embed_dim, config.decoder_hidden_size),
        )
        self.num_classes = num_classes

    def _decode_head_forward_with_gsd(self, encoder_hidden_states, gsd: torch.Tensor) -> torch.Tensor:
        """Reimplementación de SegformerDecodeHead.forward (transformers
        modeling_segformer.py) con la inyección del GSD añadida en el
        punto exacto antes del dropout + classifier."""
        head = self.decode_head
        batch_size = encoder_hidden_states[-1].shape[0]

        all_hidden_states = ()
        for encoder_hidden_state, linear_proj in zip(encoder_hidden_states, head.linear_projections):
            height, width = encoder_hidden_state.shape[2], encoder_hidden_state.shape[3]
            encoder_hidden_state = linear_proj(encoder_hidden_state)
            encoder_hidden_state = encoder_hidden_state.transpose(1, 2)
            encoder_hidden_state = encoder_hidden_state.reshape(batch_size, -1, height, width)
            encoder_hidden_state = F.interpolate(
                encoder_hidden_state, size=encoder_hidden_states[0].size()[2:], mode="bilinear", align_corners=False
            )
            all_hidden_states += (encoder_hidden_state,)

        hidden_states = head.linear_fuse(torch.cat(all_hidden_states[::-1], dim=1))
        hidden_states = head.batch_norm(hidden_states)
        hidden_states = head.activation(hidden_states)

        # --- inyección del GSD ---
        log2_gsd = torch.log2(gsd).unsqueeze(-1)              # (B, 1)
        gsd_vec = self.gsd_embed(log2_gsd)                     # (B, decoder_hidden_size)
        hidden_states = hidden_states + gsd_vec[:, :, None, None]  # broadcast espacial
        # --------------------------

        hidden_states = head.dropout(hidden_states)
        logits = head.classifier(hidden_states)  # (B, num_classes, H/4, W/4)
        return logits

    def forward(self, pixel_values: torch.Tensor, gsd: torch.Tensor, labels: torch.Tensor | None = None):
        """
        pixel_values: (B, 3, H, W) — ya normalizado como espera SegFormer.
        gsd: (B,) float — el GSD de cada parche (en metros/píxel).
        labels: (B, num_classes, H, W) float, suma 1 por píxel — opcional.
        """
        outputs = self.segformer(pixel_values, output_hidden_states=True)
        encoder_hidden_states = outputs.hidden_states

        logits = self._decode_head_forward_with_gsd(encoder_hidden_states, gsd)
        logits = F.interpolate(logits, size=pixel_values.shape[2:], mode="bilinear", align_corners=False)

        loss = None
        if labels is not None:
            loss = soft_cross_entropy(logits, labels)

        return SemanticSegmenterOutput(loss=loss, logits=logits)


def build_model(local_model_path: str, num_classes: int = 9, gsd_embed_dim: int = 32) -> GSDAwareSegformer:
    base_model = SegformerForSemanticSegmentation.from_pretrained(local_model_path)
    return GSDAwareSegformer(base_model, num_classes=num_classes, gsd_embed_dim=gsd_embed_dim)