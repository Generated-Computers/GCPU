"""Greedy token of the draft head from an FP8 copy of the LM head.

A draft replay ends in the LM head: B rows of the hidden size against every vocabulary row, then argmax. For small B
that is a memory-bound read of the whole matrix (Qwen4: 248,320 x 2,048 bf16 = 1.0 GB, 166-206 us on a B300 for 1-64
rows, a third to a half of a replay). Drafts only have to be good guesses (the target verifies every one), so the draft
head reads an FP8 (e4m3) copy with one scale per vocabulary row, and its input rows are quantized per row as well:
cuBLAS row-wise-scaled FP8 GEMM (torch._scaled_mm), 120-141 us for 1-64 rows. The target's own logits are untouched.
"""
import torch


class FP8DraftHead:
    """argmax over vocab of hidden @ W[:vocab].T, with W and hidden in FP8 (row-wise scales)."""

    def __init__(self, weight, vocab):
        self.vocab = vocab
        V = (vocab + 15) // 16 * 16                          # cuBLAS FP8: dimensions in multiples of 16
        w = torch.zeros(V, weight.shape[1], dtype=torch.float32, device=weight.device)
        w[:vocab] = weight[:vocab].float()
        scale = (w.abs().amax(dim=1) / 448.0).clamp_min(1e-12)
        self.wt = (w / scale[:, None]).to(torch.float8_e4m3fn).t()   # [H, V], column-major as _scaled_mm wants
        self.sb = scale.view(1, -1).contiguous()
        del w

    def __call__(self, x):
        xa = x.float()
        sa = (xa.abs().amax(dim=1, keepdim=True) / 448.0).clamp_min(1e-12)
        xq = (xa / sa).to(torch.float8_e4m3fn)
        lg = torch._scaled_mm(xq, self.wt, scale_a=sa, scale_b=self.sb, out_dtype=torch.bfloat16)
        return lg[:, :self.vocab].argmax(dim=-1)
