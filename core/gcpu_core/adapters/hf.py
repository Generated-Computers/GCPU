"""HF transformers adapter: any AutoModelForCausalLM whose attention goes through AttentionInterface.

Boot-time only. The adapter
  * loads the model with an attention function ("gcpu_paged") that writes K/V into a paged pool at
    slot_mapping and reads each row's context through block_table (so gcpu owns KV placement);
  * allocates the model-ABI buffers the GPU scheduler writes every step;
  * captures one CUDA graph per decode bucket and per mixed token budget, and hands the raw cudaGraph_t over.

Attention: in bf16/fp16 vLLM's FlashAttention-2 paged varlen kernel (same KV layout; mixed steps pack many
sequences). In fp32 a gather + SDPA reference, which handles one sequence per mixed step (mixed_rows = 1).
"""
import torch
import torch.nn.functional as F
from transformers import AttentionInterface, AutoModelForCausalLM

from ..engine import GRAPH_DECODE
from .common import ABIBuffers, capture_raw

_ACTIVE = None   # adapter whose buffers the attention function uses (one model per process)


def _gcpu_paged_attention(module, q, k, v, attention_mask, scaling=None, dropout=0.0, **kwargs):
    A, b = _ACTIVE, _ACTIVE.abi
    li = module.layer_idx
    B, H, Q, D = q.shape
    KVH, T, R = k.shape[1], B * Q, A.cur_rows                   # T tokens packed into R rows (sequences)
    kc, vc = A.k_cache[li], A.v_cache[li]                      # [nblocks * block_size, KVH, D]
    sm = b.slot_mapping[:T]
    kc.index_copy_(0, sm, k.transpose(1, 2).reshape(T, KVH, D))
    vc.index_copy_(0, sm, v.transpose(1, 2).reshape(T, KVH, D))
    if A.attn == "flash":                                      # vLLM's FlashAttention-2, paged varlen
        out = torch.zeros(T, H, D, dtype=q.dtype, device=q.device)
        A.flash(q.transpose(1, 2).reshape(T, H, D), kc.view(-1, A.block_size, KVH, D), vc.view(-1, A.block_size, KVH, D),
                max_seqlen_q=A.cur_maxq, cu_seqlens_q=b.query_start_loc[:R + 1], max_seqlen_k=A.L,
                seqused_k=b.seq_lens[:R], softmax_scale=scaling, causal=True, block_table=b.block_table[:R],
                out=out, fa_version=2)
        return out.view(B, Q, H, D), None
    assert R == B, "the SDPA reference takes one sequence per batch row"
    gi = (b.block_table[:B].long().unsqueeze(-1) * A.block_size + A.ar_bs).view(B, A.L)
    kg = kc[gi].permute(0, 2, 1, 3)                            # [B, KVH, L, D], logical position order
    vg = vc[gi].permute(0, 2, 1, 3)
    mask = A.ar_L.view(1, 1, 1, A.L) <= b.positions[:T].view(B, 1, Q, 1)
    o = F.scaled_dot_product_attention(q, kg, vg, attn_mask=mask, scale=scaling, enable_gqa=KVH != H)
    return o.transpose(1, 2).contiguous(), None


AttentionInterface.register("gcpu_paged", _gcpu_paged_attention)


class HFAdapter:
    name = "hf"

    def __init__(self, model_path, dtype="bfloat16", max_model_len=2048, block_size=16, nslots=32,
                 max_rows=32, max_tokens=256, kv_tokens=None, attn="auto"):
        self.model_path, self.dtype = model_path, getattr(torch, dtype)
        if attn == "auto":
            attn = "flash" if self.dtype in (torch.bfloat16, torch.float16) else "sdpa"
        self.attn = attn          # "flash": vLLM FA2 paged kernel; "sdpa": gather + SDPA reference (any dtype)
        self.mixed_rows = max_rows if attn == "flash" else 1
        assert max_model_len % block_size == 0
        self.max_model_len, self.block_size = max_model_len, block_size
        self.max_blocks_per_seq = max_model_len // block_size
        self.nslots, self.max_rows, self.max_tokens = nslots, max_rows, max(max_tokens, max_rows)
        kv_tokens = kv_tokens or nslots * max_model_len
        self.nblocks = -(-kv_tokens // block_size) + 1             # +1: block 0 is gcpu's trash block
        self._keep = []

    @torch.inference_mode()
    def load(self):
        global _ACTIVE
        dev = torch.device("cuda")
        self.model = AutoModelForCausalLM.from_pretrained(self.model_path, dtype=self.dtype,
                                                          attn_implementation="gcpu_paged").to(dev).eval()
        cfg = self.model.config
        tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        nl = tc.num_hidden_layers
        kvh = getattr(tc, "num_key_value_heads", None) or tc.num_attention_heads
        hd = getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads
        n = self.nblocks * self.block_size
        self.k_cache = [torch.zeros(n, kvh, hd, dtype=self.dtype, device=dev) for _ in range(nl)]
        self.v_cache = [torch.zeros(n, kvh, hd, dtype=self.dtype, device=dev) for _ in range(nl)]
        self.kv_bytes = 2 * nl * n * kvh * hd * self.k_cache[0].element_size()
        self.vocab = self.model.get_output_embeddings().weight.shape[0]
        self.abi = ABIBuffers(self.max_tokens, self.max_rows, self.max_blocks_per_seq, self.vocab, dev)
        if self.attn == "flash":
            from vllm.vllm_flash_attn import flash_attn_varlen_func
            self.flash = flash_attn_varlen_func
        self.L = self.max_blocks_per_seq * self.block_size
        self.ar_bs = torch.arange(self.block_size, device=dev)
        self.ar_L = torch.arange(self.L, device=dev)
        self.stream = torch.cuda.Stream()
        self.pool = torch.cuda.graph_pool_handle()
        _ACTIVE = self

    def _step(self, kind, size, rows):
        b = self.abi
        self.cur_rows, self.cur_maxq = rows, (1 if kind == GRAPH_DECODE else size)
        if kind == GRAPH_DECODE:                                   # [rows, 1]
            out = self.model(input_ids=b.input_ids[:size].view(size, 1),
                             position_ids=b.positions[:size].view(size, 1), use_cache=False, logits_to_keep=1)
            b.logits[:size].copy_(out.logits[:, -1, :])
        else:                                                      # [1, size], rows packed varlen
            out = self.model(input_ids=b.input_ids[:size].view(1, size),
                             position_ids=b.positions[:size].view(1, size), use_cache=False,
                             logits_to_keep=b.logits_idx[:rows])
            b.logits[:rows].copy_(out.logits[0])

    @torch.inference_mode()
    def capture(self, kind, size, rows):
        """Capture one step into a raw cudaGraph_t (device pointer values are baked in; the scheduler
        rewrites the buffer contents before each replay). Returns the graph handle as an int."""
        assert rows <= (size if kind == GRAPH_DECODE else self.mixed_rows)
        self.abi.dummy(kind, size, rows)
        return capture_raw(lambda: self._step(kind, size, rows), self.stream, self.pool, self._keep)

    def buffers(self):
        return dict(self.abi.pointers(), vocab=self.vocab, logits_stride=self.vocab, max_logits=self.abi.max_logits,
                    vocab_offset=0, vocab_total=self.vocab, mixed_nlog=0,
                    max_tokens=self.max_tokens, max_rows=self.max_rows, nblocks=self.nblocks,
                    block_size=self.block_size, max_blocks_per_seq=self.max_blocks_per_seq,
                    max_model_len=self.max_model_len, max_prompt=self.max_model_len - 1)
