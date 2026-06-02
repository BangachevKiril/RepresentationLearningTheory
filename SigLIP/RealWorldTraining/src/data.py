"""
Data loading for SigLIP training.

Two paths:
  * WebDataset (`.tar` shards) produced by img2dataset for CC3M / CC12M /
    DataComp-small. Each sample has an image (`jpg`/`png`/`webp`) and a caption
    (`txt`; `json` metadata optional). This is the real training path.
  * A synthetic in-memory dataset (random pixels + random token ids) so the
    entire train loop can be smoke-tested on CPU with zero downloads.

Image preprocessing follows SigLIP: resize/crop to `image_size`, scale to
[-1, 1] via mean=std=0.5 (inception normalization), which is what the timm
SigLIP ViTs expect.
"""

import io
import random
import torch
from torch.utils.data import IterableDataset, Dataset


# SigLIP / inception normalization -> pixels in [-1, 1].
IMAGE_MEAN = (0.5, 0.5, 0.5)
IMAGE_STD = (0.5, 0.5, 0.5)


def build_image_transform(image_size: int = 224, train: bool = True):
    from torchvision import transforms
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                image_size, scale=(0.7, 1.0), ratio=(0.75, 1.333),
                interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ])
    return transforms.Compose([
        transforms.Resize(image_size,
                          interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
    ])


# --------------------------------------------------------------------------- #
# Tokenizer wrapper
# --------------------------------------------------------------------------- #
class SiglipTextTokenizer:
    """Thin wrapper over the HF SigLIP SentencePiece tokenizer.

    Produces fixed-length right-padded input_ids and an attention mask.
    Falls back to a trivial byte-level tokenizer ONLY for the synthetic smoke
    test if transformers is unavailable.
    """

    def __init__(self, name: str = "google/siglip-base-patch16-224", max_len: int = 64):
        self.max_len = max_len
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 1
        self.vocab_size = self.tok.vocab_size

    def __call__(self, texts):
        enc = self.tok(
            list(texts), padding="max_length", truncation=True,
            max_length=self.max_len, return_tensors="pt",
        )
        # SigLIP canonicalizes (lowercase + whitespace/punct normalization)
        # internally via the processor; AutoTokenizer applies the same SP model.
        return enc["input_ids"], enc["attention_mask"]


# --------------------------------------------------------------------------- #
# WebDataset path
# --------------------------------------------------------------------------- #
def build_webdataset(shards, image_size: int, tokenizer: SiglipTextTokenizer,
                     train: bool = True, shuffle: int = 5000):
    """Return a webdataset pipeline yielding (image_tensor, caption_str).

    `shards` is a brace-expandable path or list, e.g.
    "/data/cc12m/{00000..01242}.tar".  Tokenization is done in the collate fn
    so it can batch efficiently.
    """
    import webdataset as wds

    transform = build_image_transform(image_size, train)

    def decode_sample(sample):
        # find an image field and a caption field
        img_bytes = None
        for ext in ("jpg", "jpeg", "png", "webp"):
            if ext in sample:
                img_bytes = sample[ext]
                break
        caption = None
        if "txt" in sample:
            caption = sample["txt"].decode("utf-8") if isinstance(sample["txt"], bytes) else sample["txt"]
        elif "json" in sample:
            import json
            meta = json.loads(sample["json"])
            caption = meta.get("caption") or meta.get("alt_text") or ""
        if img_bytes is None or not caption:
            return None
        from PIL import Image
        try:
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception:
            return None
        return transform(img), caption

    pipeline = wds.WebDataset(shards, resampled=train, shardshuffle=train,
                              handler=wds.warn_and_continue, nodesplitter=wds.split_by_node)
    if train and shuffle:
        pipeline = pipeline.shuffle(shuffle)
    pipeline = pipeline.map(decode_sample, handler=wds.warn_and_continue)
    pipeline = pipeline.select(lambda x: x is not None)
    return pipeline


def make_collate(tokenizer: SiglipTextTokenizer):
    def collate(batch):
        images = torch.stack([b[0] for b in batch], dim=0)
        captions = [b[1] for b in batch]
        input_ids, attn = tokenizer(captions)
        return images, input_ids, attn
    return collate


# --------------------------------------------------------------------------- #
# Synthetic dataset (smoke test, no downloads, no transformers/timm needed)
# --------------------------------------------------------------------------- #
class SyntheticPairs(Dataset):
    """Random images + random token-id captions. For pipeline smoke testing.

    Importantly, it injects a weak image<->text correlation (a shared latent
    per index) so the loss can actually decrease, exercising the optimizer.
    """

    def __init__(self, n: int = 4096, image_size: int = 224, vocab_size: int = 32000,
                 max_len: int = 64, pad_id: int = 1, n_classes: int = 50, seed: int = 0):
        self.n = n
        self.image_size = image_size
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.pad_id = pad_id
        self.n_classes = n_classes
        g = torch.Generator().manual_seed(seed)
        self.labels = torch.randint(0, n_classes, (n,), generator=g)
        # per-class image mean and token signature so the task is learnable
        self.class_img = torch.randn(n_classes, 3, 1, 1, generator=g)
        self.class_tokens = torch.randint(5, vocab_size, (n_classes, 8), generator=g)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        c = int(self.labels[idx])
        img = 0.6 * self.class_img[c] + 0.4 * torch.randn(3, self.image_size, self.image_size)
        img = img.expand(3, self.image_size, self.image_size).clone()
        ids = torch.full((self.max_len,), self.pad_id, dtype=torch.long)
        sig = self.class_tokens[c]
        ids[:8] = sig
        attn = torch.zeros(self.max_len, dtype=torch.long)
        attn[:8] = 1
        return img, ids, attn


def synthetic_collate(batch):
    images = torch.stack([b[0] for b in batch], dim=0)
    input_ids = torch.stack([b[1] for b in batch], dim=0)
    attn = torch.stack([b[2] for b in batch], dim=0)
    return images, input_ids, attn
