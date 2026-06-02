"""
Two-tower SigLIP model: a ViT image encoder (via timm) + a from-scratch text
Transformer, each producing an L2-normalized embedding in a shared space.

Design choices (documented in docs/EXPERIMENT_PLAN.md):
  * Image tower: timm SigLIP ViT if available (MAP attention-pool head, no CLS),
    e.g. `vit_small_patch16_siglip_224`. Falls back to a standard timm ViT with
    global-average pooling if the siglip variant is unavailable in the installed
    timm version. Either way we add a linear projection to `embed_dim`.
  * Text tower: a standard bidirectional Transformer encoder (NOT causal),
    learned positional embeddings, final LayerNorm, LAST-token pooling (matching
    SigLIP's text head), then a linear projection to `embed_dim`. Vocab 32000,
    max length 64.
  * Both embeddings are L2-normalized before the loss.

The temperature `t` and relative bias `b_rel` live in the LOSS module
(src/loss.py), not here, so they can be frozen/swept independently of the towers.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Image tower
# --------------------------------------------------------------------------- #
class ImageTower(nn.Module):
    def __init__(self, model_name: str, embed_dim: int, image_size: int = 224,
                 pretrained: bool = False):
        super().__init__()
        import timm
        # timm only ships genuine SigLIP towers (MAP attention-pool head) for
        # base and larger (e.g. vit_base_patch16_siglip_224); there is no
        # `vit_small_patch16_siglip_*`. For the small config we build a plain
        # ViT-S/16 but add the SAME MAP head via global_pool='map', so both
        # configs use SigLIP-style attention pooling (faithful, no avg-pool
        # downgrade). If even that fails, fall back to avg pooling.
        fallback = {
            "vit_small_patch16_siglip_224": "vit_small_patch16_224",
            "vit_base_patch16_siglip_224": "vit_base_patch16_224",
            "vit_large_patch16_siglip_224": "vit_large_patch16_224",
        }
        self.used_fallback = False
        try:
            self.trunk = timm.create_model(
                model_name, pretrained=pretrained, num_classes=0,
                img_size=image_size,
            )
        except Exception:
            fb = fallback.get(model_name, "vit_small_patch16_224")
            try:
                self.trunk = timm.create_model(
                    fb, pretrained=pretrained, num_classes=0,
                    img_size=image_size, global_pool="map",
                )
            except Exception:
                self.trunk = timm.create_model(
                    fb, pretrained=pretrained, num_classes=0,
                    img_size=image_size, global_pool="avg",
                )
            self.used_fallback = True
            self._fallback_name = fb + " (map head)"

        feat_dim = self.trunk.num_features
        self.proj = nn.Linear(feat_dim, embed_dim, bias=False)

    def forward(self, pixel_values):
        feats = self.trunk(pixel_values)         # [B, feat_dim] (pooled)
        return self.proj(feats)                  # [B, embed_dim] (unnormalized)


# --------------------------------------------------------------------------- #
# Text tower (from scratch)
# --------------------------------------------------------------------------- #
class TextTower(nn.Module):
    def __init__(self, vocab_size: int = 32000, max_len: int = 64,
                 width: int = 384, depth: int = 12, heads: int = 6,
                 mlp_ratio: float = 4.0, embed_dim: int = 384,
                 pad_id: int = 1):
        super().__init__()
        self.max_len = max_len
        self.pad_id = pad_id
        self.token_embed = nn.Embedding(vocab_size, width)
        self.pos_embed = nn.Parameter(torch.empty(1, max_len, width))
        nn.init.normal_(self.pos_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=int(width * mlp_ratio),
            activation="gelu", batch_first=True, norm_first=True,
            dropout=0.0,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.ln_final = nn.LayerNorm(width, eps=1e-6)
        self.proj = nn.Linear(width, embed_dim, bias=True)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, input_ids, attention_mask=None):
        # input_ids: [B, L] padded to max_len. attention_mask: [B, L] (1=keep).
        B, L = input_ids.shape
        x = self.token_embed(input_ids) + self.pos_embed[:, :L]
        # TransformerEncoder expects src_key_padding_mask True where PADDED.
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0
        else:
            key_padding_mask = input_ids == self.pad_id
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        x = self.ln_final(x)
        # SigLIP pools the LAST token. Inputs are right-padded to fixed length,
        # so the semantically-last real token is at the last non-pad position.
        if attention_mask is not None:
            lengths = attention_mask.sum(dim=1).clamp(min=1) - 1   # last real idx
        else:
            lengths = (input_ids != self.pad_id).sum(dim=1).clamp(min=1) - 1
        pooled = x[torch.arange(B, device=x.device), lengths]      # [B, width]
        return self.proj(pooled)                                   # [B, embed_dim]


# --------------------------------------------------------------------------- #
# Combined model
# --------------------------------------------------------------------------- #
class SigLIPModel(nn.Module):
    def __init__(self, embed_dim: int = 384, image_model: str = "vit_small_patch16_siglip_224",
                 image_size: int = 224, vocab_size: int = 32000, max_len: int = 64,
                 text_width: int = 384, text_depth: int = 12, text_heads: int = 6,
                 pad_id: int = 1, pretrained_image: bool = False):
        super().__init__()
        self.image = ImageTower(image_model, embed_dim, image_size, pretrained_image)
        self.text = TextTower(vocab_size, max_len, text_width, text_depth,
                              text_heads, 4.0, embed_dim, pad_id)
        self.embed_dim = embed_dim

    def encode_image(self, pixel_values, normalize: bool = True):
        z = self.image(pixel_values)
        return F.normalize(z, dim=-1) if normalize else z

    def encode_text(self, input_ids, attention_mask=None, normalize: bool = True):
        z = self.text(input_ids, attention_mask)
        return F.normalize(z, dim=-1) if normalize else z

    def forward(self, pixel_values, input_ids, attention_mask=None):
        img = self.encode_image(pixel_values)
        txt = self.encode_text(input_ids, attention_mask)
        return img, txt


CONFIGS = {
    # name: (image_model, embed_dim, text_width, text_depth, text_heads)
    "S16": ("vit_small_patch16_siglip_224", 384, 384, 12, 6),
    "B16": ("vit_base_patch16_siglip_224", 768, 768, 12, 12),
}


def build_model(config: str = "S16", image_size: int = 224, vocab_size: int = 32000,
                max_len: int = 64, pad_id: int = 1, pretrained_image: bool = False):
    image_model, embed_dim, tw, td, th = CONFIGS[config]
    return SigLIPModel(
        embed_dim=embed_dim, image_model=image_model, image_size=image_size,
        vocab_size=vocab_size, max_len=max_len, text_width=tw, text_depth=td,
        text_heads=th, pad_id=pad_id, pretrained_image=pretrained_image,
    )
