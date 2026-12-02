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
