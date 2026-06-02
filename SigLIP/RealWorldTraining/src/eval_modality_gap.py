"""
Evaluate the modality gap of a trained SigLIP checkpoint.

Computes, on a labeled image set (default: ImageNet-val style ImageFolder) with
per-class text prompts:

  1. Learned scalars:        t and b_rel from the checkpoint.
  2. Centroid gap:           || mean(img_emb) - mean(txt_emb) ||  (Liang et al. 2022).
  3. Relative Modality Gap:   scale-robust normalized centroid distance.
  4. Linear separability:     can a linear classifier tell image vs text embeds
                              apart?  Logistic-regression test accuracy + a
                              perceptron "perfectly separable?" check (the test
                              used in arXiv:2509.18552 Fig. 3).
  5. Empirical margin & rel-bias (paper's extraction):
        p5_pos  = 5th percentile of SAME-class image-text cosines
        p95_neg = 95th percentile of DIFFERENT-class image-text cosines
        m_emp   = (p5_pos - p95_neg) / 2
        brel_emp= (p5_pos + p95_neg) / 2
     Reports whether the gap condition  m_emp > |brel_emp|  holds.
  6. User's percentile metric (image<->text, same vs different label):
        gap_exists := p5_pos > p95_neg   (bottom-5% same-label beats top-5% diff-label)
  7. Sanity: zero-shot top-1 accuracy.

All similarities are between L2-normalized embeddings (cosine).

Usage:
  python3 src/eval_modality_gap.py --ckpt runs/brel0.3/final.pt \
      --config S16 --imagenet-val /data/imagenet/val \
      --classnames assets/imagenet_classnames.json \
      --tokenizer google/siglip-base-patch16-224 --out runs/brel0.3/eval.json
"""

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_model                      # noqa: E402
import data as datamod                              # noqa: E402


# --------------------------------------------------------------------------- #
# Linear separability probes (torch-only; no sklearn dependency)
# --------------------------------------------------------------------------- #
def logistic_separability(img_emb, txt_emb, device, epochs=300, lr=0.1):
    """Train a linear classifier to predict modality (image=1, text=0).

    Balanced classes, 80/20 split, returns held-out accuracy (chance = 0.5).
    """
    n = min(img_emb.shape[0], txt_emb.shape[0])
    g = torch.Generator().manual_seed(0)
    img_idx = torch.randperm(img_emb.shape[0], generator=g)[:n]
    txt_idx = torch.randperm(txt_emb.shape[0], generator=g)[:n]
    X = torch.cat([img_emb[img_idx], txt_emb[txt_idx]], 0).to(device)
    y = torch.cat([torch.ones(n), torch.zeros(n)]).to(device)
    perm = torch.randperm(2 * n, generator=g)
    X, y = X[perm], y[perm]
    split = int(0.8 * 2 * n)
    Xtr, ytr, Xte, yte = X[:split], y[:split], X[split:], y[split:]

    clf = torch.nn.Linear(X.shape[1], 1).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        out = clf(Xtr).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(out, ytr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (clf(Xte).squeeze(-1) > 0).float()
        acc = (pred == yte).float().mean().item()
    return acc


def perceptron_separable(img_emb, txt_emb, device, max_epochs=200):
    """Run the perceptron algorithm; return (separable_bool, final_error_rate).

    Matches the test in arXiv:2509.18552: image embeds vs text embeds, look for a
    hyperplane through the origin with zero misclassification.
    """
    n = min(img_emb.shape[0], txt_emb.shape[0])
    g = torch.Generator().manual_seed(0)
    img_idx = torch.randperm(img_emb.shape[0], generator=g)[:n]
    txt_idx = torch.randperm(txt_emb.shape[0], generator=g)[:n]
    X = torch.cat([img_emb[img_idx], txt_emb[txt_idx]], 0).to(device)
    y = torch.cat([torch.ones(n), -torch.ones(n)]).to(device)   # +1 image, -1 text
    w = torch.zeros(X.shape[1], device=device)
    last_err = 1.0
    for _ in range(max_epochs):
        margins = y * (X @ w)
        mis = margins <= 0
        err = mis.float().mean().item()
        last_err = err
        if err == 0.0:
            return True, 0.0
        # batch perceptron update
        w = w + (y[mis].unsqueeze(1) * X[mis]).sum(0)
    return False, last_err


# --------------------------------------------------------------------------- #
# Embedding extraction
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_image_embeds(model, val_dir, image_size, device, batch=256, workers=8,
                         max_images=None):
    from torchvision import datasets
    transform = datamod.build_image_transform(image_size, train=False)
    ds = datasets.ImageFolder(val_dir, transform=transform)
    if max_images is not None and max_images < len(ds):
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(ds), generator=g)[:max_images].tolist()
        ds = torch.utils.data.Subset(ds, idx)
    loader = DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False)
    embs, labels = [], []
    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True)
        z = model.encode_image(imgs, normalize=True)
        embs.append(z.float().cpu())
        labels.append(lbls)
    return torch.cat(embs), torch.cat(labels)


@torch.no_grad()
def extract_text_embeds(model, classnames, templates, tokenizer, device):
    """One averaged, re-normalized embedding per class (prompt ensembling)."""
    embs = []
    for name in classnames:
        prompts = [t.format(name) for t in templates]
        ids, attn = tokenizer(prompts)
        ids, attn = ids.to(device), attn.to(device)
        z = model.encode_text(ids, attn, normalize=True)   # [T, d]
        z = F.normalize(z.mean(0), dim=-1)                  # ensemble then renorm
        embs.append(z.float().cpu())
    return torch.stack(embs)                                # [C, d]


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def centroid_gap(img_emb, txt_emb):
    return (img_emb.mean(0) - txt_emb.mean(0)).norm().item()


def relative_modality_gap(img_emb, txt_emb, matched_txt):
    """RMG (Two Effects, One Trigger, 2404.07983): cross-modal matched distance
    normalized by within-modality + cross-modal distances.  matched_txt[i] is the
    text embedding of image i's class.  Uses a sample for the O(n^2) within terms.
    """
    g = torch.Generator().manual_seed(0)
    n = img_emb.shape[0]
    s = min(n, 2000)
    idx = torch.randperm(n, generator=g)[:s]
    I, T = img_emb[idx], matched_txt[idx]

    def pdist_mean(A, B):
        return torch.cdist(A, B).mean().item()

    cross_matched = (I - T).norm(dim=1).mean().item()
    within_img = pdist_mean(I, I)
    within_txt = pdist_mean(T, T)
    denom = 0.5 * (within_img + within_txt) + cross_matched
    return cross_matched / denom if denom > 0 else float("nan")


def percentile_margin_metric(img_emb, labels, txt_emb, device, n_diff_sample=2_000_000):
    """Compute SAME-class vs DIFFERENT-class image<->text cosine percentiles.

    Returns dict with p5_pos, p95_neg, empirical margin & relative bias, and the
    user's gap_exists boolean.
    """
    img_emb = img_emb.to(device)
    txt_emb = txt_emb.to(device)          # [C, d], one per class
    labels = labels.to(device)
    # full image x class similarity [N, C]
    sims = img_emb @ txt_emb.t()
    N, C = sims.shape
    same = sims[torch.arange(N, device=device), labels]          # [N] same-class
    # different-class: mask out the true class, sample for the percentile.
    mask = torch.ones_like(sims, dtype=torch.bool)
    mask[torch.arange(N, device=device), labels] = False
    diff_all = sims[mask]                                          # [N*(C-1)]
    if diff_all.numel() > n_diff_sample:
        g = torch.Generator(device=device).manual_seed(0)
        sel = torch.randperm(diff_all.numel(), generator=g, device=device)[:n_diff_sample]
        diff_all = diff_all[sel]

    p5_pos = torch.quantile(same.float(), 0.05).item()
    p95_neg = torch.quantile(diff_all.float(), 0.95).item()
    m_emp = (p5_pos - p95_neg) / 2.0
    brel_emp = (p5_pos + p95_neg) / 2.0
    return {
        "p5_same_class": p5_pos,
        "p95_diff_class": p95_neg,
        "empirical_margin_m": m_emp,
        "empirical_b_rel": brel_emp,
        "gap_condition_m_gt_absbrel": bool(m_emp > abs(brel_emp)),
        "user_gap_exists_p5pos_gt_p95neg": bool(p5_pos > p95_neg),
        "n_same": int(same.numel()),
        "n_diff_sampled": int(diff_all.numel()),
    }


@torch.no_grad()
def zero_shot_acc(img_emb, labels, txt_emb, device):
    img_emb = img_emb.to(device)
    txt_emb = txt_emb.to(device)
    labels = labels.to(device)
    logits = img_emb @ txt_emb.t()
    pred = logits.argmax(1)
    return (pred == labels).float().mean().item()


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--config", default="S16", choices=["S16", "B16"])
    p.add_argument("--imagenet-val", required=True, help="ImageFolder root")
    p.add_argument("--classnames", default=None, help="json list of class names (ordered by folder)")
    p.add_argument("--templates", default=None, help="json list of prompt templates")
    p.add_argument("--tokenizer", default="google/siglip-base-patch16-224")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--max-images", type=int, default=None, help="subsample val for speed")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu")

    tokenizer = datamod.SiglipTextTokenizer(args.tokenizer, args.max_len)
    model = build_model(args.config, args.image_size, tokenizer.vocab_size,
                        args.max_len, tokenizer.pad_id).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # class names: from file, else fall back to folder names (wnids) with a warning.
    from torchvision import datasets
    folder = datasets.ImageFolder(args.imagenet_val)
    folder_classes = folder.classes
    if args.classnames:
        classnames = json.load(open(args.classnames))
        assert len(classnames) == len(folder_classes), \
            f"classnames ({len(classnames)}) != folders ({len(folder_classes)})"
    else:
        print("[warn] no --classnames; using folder names as prompts "
              "(zero-shot acc will be meaningless but gap metrics still valid)")
        classnames = folder_classes
    templates = json.load(open(args.templates)) if args.templates else ["a photo of a {}."]

    print("[eval] extracting image embeddings ...", flush=True)
    img_emb, labels = extract_image_embeds(model, args.imagenet_val, args.image_size,
                                           device, max_images=args.max_images)
    print(f"[eval] {img_emb.shape[0]} image embeddings, dim {img_emb.shape[1]}", flush=True)
    print("[eval] extracting text (class) embeddings ...", flush=True)
    txt_emb = extract_text_embeds(model, classnames, templates, tokenizer, device)

    matched_txt = txt_emb[labels]   # [N, d] each image's class text

    # Linear/perceptron separability is only meaningful when the number of points
    # per modality exceeds the embedding dimension (otherwise generic points are
    # trivially separable through the origin). We therefore run the separability
    # probes on the IMAGE cloud (N points) vs the MATCHED-TEXT cloud (N points,
    # = each image's class text), so n = N >> d, rather than on the C(=#classes)
    # class centroids where n=C can be <= d.
    dim = int(img_emb.shape[1])
    n_sep = min(img_emb.shape[0], matched_txt.shape[0])
    if n_sep <= dim:
        print(f"[warn] separability uses n={n_sep} points per modality but dim={dim}; "
              f"n<=dim makes through-origin separability trivial. Add more images.")

    results = {
        "ckpt": args.ckpt,
        "learned_t": float(ckpt.get("t", float("nan"))),
        "learned_b_rel": float(ckpt.get("b_rel", float("nan"))),
        "n_images": int(img_emb.shape[0]),
        "n_classes": int(txt_emb.shape[0]),
        "embed_dim": dim,
        "centroid_gap": centroid_gap(img_emb, txt_emb),
        "relative_modality_gap": relative_modality_gap(img_emb, txt_emb, matched_txt),
        "logistic_separability_acc": logistic_separability(img_emb, matched_txt, device),
    }
    sep, err = perceptron_separable(img_emb, matched_txt, device)
    results["perceptron_separable"] = sep
    results["perceptron_error_rate"] = err
    results.update(percentile_margin_metric(img_emb, labels, txt_emb, device))
    results["zero_shot_top1"] = zero_shot_acc(img_emb, labels, txt_emb, device)

    print("\n==== MODALITY GAP REPORT ====")
    for k, v in results.items():
        print(f"  {k}: {v}")
    print("=============================\n")

    if args.out:
        json.dump(results, open(args.out, "w"), indent=2)
        print(f"[eval] wrote {args.out}")


if __name__ == "__main__":
    main()
