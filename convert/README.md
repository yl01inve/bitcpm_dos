# GGUF -> MC4C converter

`gguf_to_minicpm_c.py` converts `model/bitcpm4-0.5b-tq2_0.gguf`
(MiniCPM4 0.5B, arch `minicpm`, file_type 37) into:

* `out/model.bin` — "MC4C" v1 little-endian, header + raw weights (~243 MB)
* `out/tokenizer.bin` — karpathy llama2.c BPE format
* `out/meta.json` — summary + per-tensor byte table

Run: `python3 convert/gguf_to_minicpm_c.py`

## Tensor type 35 == mainline TQ2_0 (ternary 2-bit)

The file stores 168 quantised matrices with GGUF tensor type id **35**.
Upstream llama.cpp calls this **TQ2_0** (`BLOCK_TQ2_0`, `QK_K=256`).  It is
*not* the fork's `TQ2_T` (id 164) trellis format.  The on-disk block is
**66 bytes**: `uint8_t qs[64]; ggml_half d;` (little-endian fp16).

Exact dequantisation, taken verbatim from mainline llama.cpp
`ggml-quants.c : dequantize_row_tq2_0`:

```c
d = fp16(x[i].d);
for (j = 0; j < 64; j += 32)          /* two halves of 128 weights */
  for (l = 0; l < 4; ++l)             /* 2-bit plane */
    for (m = 0; m < 32; ++m) {        /* 32 bytes */
      q = (qs[j+m] >> (2*l)) & 3;     /* code in {0,1,2} (3 never used) */
      y[..] = (float)(q - 1) * d;     /* trit: 0->-1, 1->0, 2->+1 */
    }
```

Weight index order is thus: block elements `0..127` come from `qs[0..31]`
(planes `l=0..3`, each 32 values), elements `128..255` from `qs[32..63]`.
`d` is the block abs-max scale.  The converter copies these 66-byte blocks
**byte-for-byte**; `model.bin` size = 316-byte header + 243,077,120 weight
bytes = 243,077,436 bytes.  (`token_embd` stays F16; norms stay F32; the
untied output is reused from `token_embd`.)

Per-tensor byte check: every span in the GGUF is contiguous and equals
`n_elems/256*66` for type 35, `n_elems*2` for F16, `n_elems*4` for F32.
`meta.json` lists all 218 tensors; `data_off=1690208`, weights total
243,077,376 B (the two 128-byte rope-factor tensors are folded into the MC4C
header, leaving 243,077,120 B copied).

## MC4C header (all little-endian)

```
char  magic[4] = "MC4C"
int32 version=1, dim=1024, hidden_dim=4096, n_layers=24, n_heads=16,
      n_kv_heads=2, vocab_size=73448, seq_len=256, orig_ctx_len=32768
float rms_eps=1e-5, embedding_scale=12.0, residual_scale=0.2857738137,
      logit_scale=4.0, rope_theta=10000.0
float rope_long[32], rope_short[32]
```

Then: `token_embd` F16[dim,vocab]; per layer 0..23 in order
`attn_norm` F32, `attn_q` TQ2, `attn_k` TQ2, `attn_v` TQ2, `attn_output`
TQ2, `ffn_norm` F32, `ffn_gate` TQ2, `ffn_up` TQ2, `ffn_down` TQ2; then
`output_norm` F32.

## Scale semantics (match llama.cpp MiniCPM graph)

* embeddings are multiplied by `embedding_scale` (12.0);
* every attention and FFN sub-layer output is multiplied by
  `residual_scale` (0.2857738137245178 = 1.4/sqrt(24)) **before** the
  residual add;
* logits are multiplied by `1/logit_scale` (0.25).  This equals the
  hard-coded `n_embd_base/n_embd = 256/1024` in `build_minicpm.cpp` and
  `1.0f/f_logit_scale` in the generic Granite graph;
* attention uses `kq_scale = 1/sqrt(head_dim) = 0.125`, head_dim = 64.

## RoPE (longrope)

`minicpm.rope.scaling.type = longrope`.  Because `n_ctx (256) <=
orig_ctx_len (32768)`, llama.cpp selects `rope_short` (`build_rope_factors`).
RoPE is `LLAMA_ROPE_TYPE_NORM` (adjacent pairs).  For pair `i` at position
`p`: `angle = p * rope_theta^(-2i/head_dim) / rope_short[i]`, then
`(x[2i],x[2i+1])` rotate by `(cos,sin)`.  In this model `rope_long` and
`rope_short` are identical.

## tokenizer.bin

karpathy llama2.c format: `int32 vocab_size`, then per token
`float32 score, int32 len, bytes`.  Tokens are written exactly as they
appear in `tokenizer.ggml.tokens`, so byte-fallback tokens remain the
literal strings `<0x00>..<0xFF>` (type 6).  `src/run.c` builds the
byte->token map by parsing those strings and implements the llama.cpp SPM
BPE (space escaped to U+2581, `add_space_prefix=true`).  Tokenization was
verified byte-identical to llama.cpp for the fixed chat prompt.
