"""
RB-SigLIP loss: the SigLIP sigmoid loss reparameterized with an explicit
*relative bias* b_rel, following "Global Minimizers of Sigmoid Contrastive
Loss" (Bangachev, Bresler, Noman, Polyanskiy, 2025; arXiv:2509.18552).

Background
----------
Standard SigLIP loss (Zhai et al. 2023, arXiv:2303.15343), using the
DeepMind/OpenCLIP sign convention, for an L2-normalized image embedding x_i
and text embedding y_j:

    L = -(1/B) sum_i sum_j  log sigmoid( z_ij * ( t * <x_i, y_j> + b ) )

with z_ij = +1 if i == j (positive/matched pair) and z_ij = -1 otherwise
(negative pair).  `t` (inverse temperature, t = exp(t_logit)) and `b` (bias)
are learnable scalars.  Standard inits: t_logit = log(10) so t = 10, b = -10.

Relative bias
-------------
The paper observes that the geometrically meaningful quantity is not `b` but
the *relative bias*  b_rel = b / t .  The decision boundary between
"positive-like" and "negative-like" inner products sits at  <x,y> = -b/t .
We reparameterize so the bias always scales with t:

    b = t * b_rel_DM          (DM = DeepMind-sign relative bias)

Throughout THIS code we use the *paper's* sign convention for the reported
relative bias, in which the decision boundary is at  <x,y> = b_rel  (positives
above, negatives below).  Concretely the logit is

    logit_ij = t * ( <x_i, y_j> - b_rel )

and the loss is

    L = -(1/B) sum_i sum_j  log sigmoid( z_ij * t * ( <x_i, y_j> - b_rel ) ).

Mapping to the standard SigLIP bias:  b = -t * b_rel  (so b_rel = -b/t).
Standard init b = -10, t = 10  ->  b_rel = +1.0.  As a learnable parameter b_rel
typically descends toward a small value (real SigLIP checkpoints sit near
b_rel ~ -0.1 in this convention, equivalently b/t ~ -0.1).

(m, b_rel)-constellation (paper Eq. 2): at a global minimizer the embeddings
satisfy   <x_i,y_i> >= m + b_rel   and   <x_i,y_j> <= -m + b_rel  (i != j),
where m is the margin.  Theorem 3.6: a modality gap (a hyperplane through the
origin separating all image embeddings from all text embeddings) exists iff
**m > |b_rel|**.  This module lets you FREEZE b_rel at chosen values to test
that prediction in a real trained model.

Distributed loss
----------------
The SigLIP loss is over the full B x B (global-batch) similarity matrix, so the
negatives must come from the *global* batch across all GPUs, not just the local
shard.  We use an all-gather-with-gradient: every rank gathers all image/text
embeddings (gradient routed back to each rank's own slice) and computes the full
N x N loss, where N = world_size * local_batch.

Gradient bookkeeping (why this is exact): every rank computes the *same* full
N x N loss L (the gathered embeddings from other ranks carry no graph, so on
rank r only its own local slice connects to that rank's model parameters).  The
all-gather's backward all-reduce-SUMs the embedding gradient across ranks, which
multiplies rank r's local-slice gradient by world_size; DDP then averages model
parameter gradients across ranks (divides by world_size).  The two factors
cancel, so the model parameter gradient equals the true global-batch gradient
(sum of every sample's contribution), not 1/world_size of it.  The loss scalars
t and b_rel are not DDP-wrapped, but since L is identical on every rank their
gradients are already identical, so they stay in sync.  Compute is world_size x
redundant (each rank does the full N x N forward/backward); negligible at N~8k.

For N up to ~16-32k and embed dim a few hundred this N x N matrix is small
(16k^2 * 4 bytes = ~1 GB) and fits comfortably on an H200.  For much larger
batches, switch to the chunked / ring-permute implementation (see OpenCLIP's
SigLipLoss dist_impl='bidir'); a note is left at the call site.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


# --------------------------------------------------------------------------- #
# Distributed all-gather that preserves gradients to the local slice.
# --------------------------------------------------------------------------- #
class _AllGatherWithGrad(torch.autograd.Function):
    """All-gather that lets gradients flow back to the local rank's input.

    Forward: returns the concatenation of `tensor` from every rank.
    Backward: each rank receives (via reduce-scatter / all-reduce of the grad)
    the gradient slice corresponding to its own input.
    """

    @staticmethod
    def forward(ctx, tensor):
        world_size = dist.get_world_size()
        ctx.world_size = world_size
        ctx.rank = dist.get_rank()
        ctx.local_bs = tensor.shape[0]
        gathered = [torch.empty_like(tensor) for _ in range(world_size)]
        dist.all_gather(gathered, tensor.contiguous())
        # all_gather is not differentiable; we re-attach the local slice below so
        # autograd can still build a graph node, and route grads in backward.
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        # grad_output is [N, ...]; sum across ranks so every rank has the full
        # gradient, then slice out this rank's portion.
        dist.all_reduce(grad_output, op=dist.ReduceOp.SUM)
        start = ctx.rank * ctx.local_bs
        end = start + ctx.local_bs
        return grad_output[start:end]


def all_gather_with_grad(tensor):
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return tensor
    return _AllGatherWithGrad.apply(tensor)


# --------------------------------------------------------------------------- #
# The loss module.
# --------------------------------------------------------------------------- #
class RBSigLipLoss(nn.Module):
    """SigLIP sigmoid loss with an explicit, optionally-frozen relative bias.

    Parameters
    ----------
    t_init : float
        Initial inverse temperature t (not the logit). Default 10.0.
    b_rel_init : float
        Initial relative bias b_rel (paper sign convention; boundary at
        <x,y> = b_rel). Default +1.0, which reproduces standard SigLIP's
        (t=10, b=-10) initialization.
    learn_t : bool
        Whether the inverse temperature is learnable. Default True.
    learn_b_rel : bool
        Whether the relative bias is learnable. Set False to FREEZE b_rel at
        b_rel_init for the modality-gap sweep. Default True.
    gather_distributed : bool
        If True, gather embeddings across all ranks so negatives come from the
        global batch. Default True.

    The forward returns (loss, stats_dict).  stats_dict reports the current
    t, b_rel, and the implied standard SigLIP bias b = -t * b_rel.
    """

    def __init__(
        self,
        t_init: float = 10.0,
        b_rel_init: float = 1.0,
        learn_t: bool = True,
        learn_b_rel: bool = True,
        gather_distributed: bool = True,
    ):
        super().__init__()
        # Parameterize t through its log for positivity and stable optimization.
        t_logit = torch.tensor(math.log(t_init), dtype=torch.float32)
        b_rel = torch.tensor(float(b_rel_init), dtype=torch.float32)

        if learn_t:
            self.t_logit = nn.Parameter(t_logit)
        else:
            self.register_buffer("t_logit", t_logit)

        if learn_b_rel:
            self.b_rel = nn.Parameter(b_rel)
        else:
            self.register_buffer("b_rel", b_rel)

        self.learn_t = learn_t
        self.learn_b_rel = learn_b_rel
        self.gather_distributed = gather_distributed

    @property
    def t(self) -> torch.Tensor:
        return self.t_logit.exp()

    def forward(self, image_embeds: torch.Tensor, text_embeds: torch.Tensor):
        """
        image_embeds, text_embeds : [local_bs, dim], expected L2-normalized.
        Returns (loss, stats).
        """
        # Defensive re-normalization (cheap; guards against upstream drift).
        image_embeds = F.normalize(image_embeds, dim=-1)
        text_embeds = F.normalize(text_embeds, dim=-1)

        local_bs = image_embeds.shape[0]

        if self.gather_distributed and dist.is_available() and dist.is_initialized() \
                and dist.get_world_size() > 1:
            all_image = all_gather_with_grad(image_embeds)
            all_text = all_gather_with_grad(text_embeds)
            rank = dist.get_rank()
        else:
            all_image = image_embeds
            all_text = text_embeds
            rank = 0

        n = all_image.shape[0]
        t = self.t
        b_rel = self.b_rel

        # Full N x N similarity and logits.  logit = t * (sim - b_rel).
        sim = all_image @ all_text.t()                      # [N, N]
        logits = t * (sim - b_rel)

        # z = +1 on the diagonal (matched), -1 off-diagonal (mismatched).
        # labels matrix: 2*I - 1.
        z = -torch.ones_like(logits)
        z.fill_diagonal_(1.0)

        # -log sigmoid(z * logits), summed over all pairs, normalized by N.
        # This is the standard SigLIP normalization (mean over rows of the
        # per-row sum); equivalent up to a constant factor to summing all pairs.
        loglik = F.logsigmoid(z * logits)
        nll = -loglik.sum(dim=-1)                            # [N]
        loss = nll.mean()

        with torch.no_grad():
            # Diagnostics: mean positive / negative similarity this batch.
            pos_sim = sim.diag().mean()
            off = sim.clone()
            off.fill_diagonal_(float("nan"))
            neg_sim = torch.nanmean(off)
            stats = {
                "loss": loss.detach(),
                "t": t.detach(),
                "b_rel": b_rel.detach(),
                "b_dm": (-t * b_rel).detach(),   # standard SigLIP bias b = -t*b_rel
                "pos_sim_mean": pos_sim,
                "neg_sim_mean": neg_sim,
                "global_batch": torch.tensor(float(n)),
            }
        return loss, stats
