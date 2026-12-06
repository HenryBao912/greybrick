"""Adam for the latent grid that only touches the rows a batch read (P10.1).

Why: plain Adam updates every latent at every step, also the ones with zero gradient.
At 2048 the grid has 8 million values and a batch reads under 7% of the cells, so most
of a step was spent on latents that did not take part in it.

Difference from plain Adam, on purpose: a row's momentum and step count only advance when
the row is read. Plain Adam keeps moving a latent between reads (its momentum decays slowly),
so the two need different learning rates.
"""
import torch


class LazyRowAdam:
    def __init__(self, grids, betas=(0.9, 0.999), eps=1e-8):
        self.b1, self.b2, self.eps = betas[0], betas[1], eps
        self.rows = [g.data.view(-1, g.shape[-1]) for g in grids]    # views: writing here writes the grid
        self.m = [torch.zeros_like(r) for r in self.rows]            # running mean of the gradient
        self.v = [torch.zeros_like(r) for r in self.rows]            # running mean of its square
        self.acc = [torch.zeros_like(r) for r in self.rows]          # scratch: gradient summed per row
        self.count = [torch.zeros(r.shape[0], 1, device=r.device) for r in self.rows]  # reads per row

    @torch.no_grad()
    def step(self, touched, lr):
        """touched: list of (grid index, row indices (N,), leaf rows (N, C) with .grad)."""
        for i, idx, leaf in touched:
            # One row can be read several times in a batch. Sum its gradients first, then read the
            # sum back for every copy: all copies of a row now compute the same update, so it does
            # not matter which copy the indexed write keeps.
            self.acc[i].index_add_(0, idx, leaf.grad)
            g = self.acc[i][idx]
            self.acc[i][idx] = 0.0
            n = self.count[i][idx] + 1.0
            m = self.b1 * self.m[i][idx] + (1 - self.b1) * g
            v = self.b2 * self.v[i][idx] + (1 - self.b2) * g * g
            self.count[i][idx], self.m[i][idx], self.v[i][idx] = n, m, v
            # Adam's start-up correction, counted per row because rows start at different times.
            step = lr * (m / (1 - self.b1 ** n)) / (torch.sqrt(v / (1 - self.b2 ** n)) + self.eps)
            self.rows[i][idx] = (self.rows[i][idx] - step).clamp(0.0, 1.0)  # stored values stay in [0, 1]


class FastRowAdam:
    """LazyRowAdam with fewer GPU calls per step (P23, cfg["fast_adam"]). The update rule is the same.

    What is different: the mean, the mean of the square and the count of a row are in one tensor (one read and one
    write per step), and the old value of a row is taken from the leaf rows, which are a copy of it, not read again.
    lr may be a number or a tensor with one value (a CUDA graph needs a tensor, see ntc/mip_run.py).
    """

    def __init__(self, grids, betas=(0.9, 0.999), eps=1e-8):
        self.b1, self.b2, self.eps = betas[0], betas[1], eps
        self.rows = [g.data.view(-1, g.shape[-1]) for g in grids]
        self.state = [torch.zeros(r.shape[0], 2 * r.shape[1] + 1, device=r.device) for r in self.rows]   # mean | mean of square | count
        self.acc = [torch.zeros_like(r) for r in self.rows]

    @torch.no_grad()
    def step(self, touched, lr):
        for i, idx, leaf in touched:
            ch = leaf.shape[1]
            self.acc[i].index_add_(0, idx, leaf.grad)               # as in LazyRowAdam: the sum per row, read back for every copy
            g = self.acc[i][idx]
            self.acc[i][idx] = 0.0
            old = self.state[i][idx]
            n = old[:, 2 * ch:] + 1.0
            m = torch.lerp(g, old[:, :ch], self.b1)                 # b1 * m + (1 - b1) * g
            v = torch.addcmul(old[:, ch:2 * ch] * self.b2, g, g, value=1 - self.b2)
            self.state[i][idx] = torch.cat([m, v, n], dim=1)
            step = (m / (1 - self.b1 ** n)).div_(torch.sqrt(v / (1 - self.b2 ** n)).add_(self.eps)).mul_(lr)
            self.rows[i][idx] = (leaf - step).clamp_(0.0, 1.0)
