#!/usr/bin/env python3
"""
Convert a MiniCPM4 (TQ2_0) GGUF into the portable "MC4C" format used by
src/run.c plus a karpathy llama2.c-style tokenizer.bin.

Usage:
    python3 convert/gguf_to_minicpm_c.py [--gguf model/bitcpm4-0.5b-tq2_0.gguf]
                                         [--out convert/out] [--seq-len 256]

Outputs (into --out):
    model.bin      MC4C v1 extended llama2.c header + raw weights
    tokenizer.bin  int32 vocab_size; per token: fp32 score, int32 len, bytes
    meta.json      human/machine readable summary + tensor byte table

The GGUF tensor type id 35 is upstream llama.cpp TQ2_0: QK=256, block=66 B
(qs[64] packed 2-bit trits + fp16 scale).  We copy those blocks verbatim.
Reference: llama.cpp ggml-quants.c: dequantize_row_tq2_0.
"""
import argparse
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Task requests using ikcheck/gguf-py: add it to sys.path.  We import it for
# constant names/collection types, but the on-disk parse below is self
# contained because upstream GGUFQuantizationType has no entry for id 35
# (TQ2_0).  The parse is byte-exact little-endian GGUF v3.
GGUFPY = os.path.abspath(os.path.join(HERE, "..", "..", "ikcheck", "gguf-py"))
if GGUFPY not in sys.path:
    sys.path.insert(0, GGUFPY)
try:
    import gguf  # noqa: F401
    HAVE_GGUF = True
except Exception:
    HAVE_GGUF = False

# gguf value type ids
(U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64) = range(13)
_SCALAR_FMT = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
               F32: "<f", BOOL: "<B", U64: "<Q", I64: "<q", F64: "<d"}
_SCALAR_SZ = {U8: 1, I8: 1, U16: 2, I16: 2, U32: 4, I32: 4, F32: 4,
              BOOL: 1, U64: 8, I64: 8, F64: 8}

# ggml tensor types we care about
T_F32 = 0
T_F16 = 1
T_TQ2_0 = 35
TQ2_QK = 256
TQ2_BLOCK = 66


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)


def read_scalar(f, t):
    return struct.unpack(_SCALAR_FMT[t], f.read(_SCALAR_SZ[t]))[0]


def read_value(f, t):
    if t == STR:
        return read_str(f)
    if t == ARR:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == STR:
            return [read_str(f) for _ in range(n)]
        if et == ARR:
            raise ValueError("nested arrays unsupported")
        fmt = _SCALAR_FMT[et]
        sz = _SCALAR_SZ[et]
        raw = f.read(sz * n)
        return list(struct.unpack("<%d%s" % (n, fmt[1]), raw))
    return read_scalar(f, t)


def parse_gguf(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError("not a GGUF file: %r" % magic)
        ver = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]

        kv = {}
        for _ in range(n_kv):
            key = read_str(f).decode("utf-8")
            vtype = struct.unpack("<I", f.read(4))[0]
            kv[key] = read_value(f, vtype)

        tensors = []
        for _ in range(n_tensors):
            name = read_str(f).decode("utf-8")
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ttype = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tensors.append({"name": name, "type": ttype, "dims": dims, "off": off})

        pos = f.tell()
        align = int(kv.get("general.alignment", 32))
        data_off = pos + ((-pos) % align)
        size = os.path.getsize(path)

        # attach raw byte spans relative to file
        for t in tensors:
            t["nbytes"] = tensor_nbytes(t["type"], t["dims"])
            t["abs"] = data_off + t["off"]
        return {"ver": ver, "kv": kv, "tensors": tensors,
                "data_off": data_off, "size": size}


def tensor_nbytes(ttype, dims):
    n = 1
    for d in dims:
        n *= d
    if ttype == T_F32:
        return n * 4
    if ttype == T_F16:
        return n * 2
    if ttype == T_TQ2_0:
        if n % TQ2_QK:
            raise ValueError("TQ2_0 element count %d not divisible by %d" % (n, TQ2_QK))
        return (n // TQ2_QK) * TQ2_BLOCK
    raise ValueError("unhandled tensor type %d" % ttype)


def get_kv_str(kv, key, default=None):
    v = kv.get(key, default)
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=os.path.join(HERE, "..", "model",
                                                   "bitcpm4-0.5b-tq2_0.gguf"))
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--seq-len", type=int, default=256)
    args = ap.parse_args()

    gg = parse_gguf(args.gguf)
    kv = gg["kv"]
    tensors = {t["name"]: t for t in gg["tensors"]}

    arch = get_kv_str(kv, "general.architecture")
    assert arch == "minicpm", arch

    dim = int(kv["minicpm.embedding_length"])
    hidden_dim = int(kv["minicpm.feed_forward_length"])
    n_layers = int(kv["minicpm.block_count"])
    n_heads = int(kv["minicpm.attention.head_count"])
    n_kv_heads = int(kv["minicpm.attention.head_count_kv"])
    vocab_size = len(kv["tokenizer.ggml.tokens"])
    rms_eps = float(kv["minicpm.attention.layer_norm_rms_epsilon"])
    emb_scale = float(kv["minicpm.embedding_scale"])
    res_scale = float(kv["minicpm.residual_scale"])
    logit_scale = float(kv["minicpm.logit_scale"])
    ctx_orig = int(kv["minicpm.context_length"])

    rope_long = []
    rope_short = []
    for t in gg["tensors"]:
        if t["name"] == "rope_factors_long.weight":
            with open(args.gguf, "rb") as fr:
                fr.seek(t["abs"])
                rope_long = list(struct.unpack("<%df" % (t["nbytes"] // 4), fr.read(t["nbytes"])))
        elif t["name"] == "rope_factors_short.weight":
            with open(args.gguf, "rb") as fr:
                fr.seek(t["abs"])
                rope_short = list(struct.unpack("<%df" % (t["nbytes"] // 4), fr.read(t["nbytes"])))

    print("arch=%s dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d" %
          (arch, dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size))
    print("rms_eps=%g emb_scale=%g res_scale=%.10g logit_scale=%g ctx_orig=%d" %
          (rms_eps, emb_scale, res_scale, logit_scale, ctx_orig))
    print("rope_long len=%d rope_short len=%d" % (len(rope_long), len(rope_short)))

    # ---- verify the raw file layout -----------------------------------
    data_off = gg["data_off"]
    expected_end = data_off
    for t in gg["tensors"]:
        abs_end = t["abs"] + t["nbytes"]
        if abs_end > expected_end:
            expected_end = abs_end
    print("data_off=%d file_size=%d expected_end=%d slack=%d" %
          (data_off, gg["size"], expected_end, gg["size"] - expected_end))
    # in GGUF tensors are contiguous and ordered; confirm no gaps/overlaps
    ordered = sorted(gg["tensors"], key=lambda t: t["abs"])
    cur = data_off
    for t in ordered:
        if t["abs"] != cur:
            print("  WARN gap/overlap before %s: expected %d got %d" %
                  (t["name"], cur, t["abs"]))
        cur = t["abs"] + t["nbytes"]
    print("contiguous end=%d total_weight_bytes=%d" % (cur, cur - data_off))

    os.makedirs(args.out, exist_ok=True)
    model_path = os.path.join(args.out, "model.bin")

    def need(name):
        if name not in tensors:
            raise KeyError("missing tensor %s" % name)
        return tensors[name]

    # Layer weight order written/read.  (name, type)
    layer_order = [
        ("blk.%d.attn_norm.weight", T_F32),
        ("blk.%d.attn_q.weight", T_TQ2_0),
        ("blk.%d.attn_k.weight", T_TQ2_0),
        ("blk.%d.attn_v.weight", T_TQ2_0),
        ("blk.%d.attn_output.weight", T_TQ2_0),
        ("blk.%d.ffn_norm.weight", T_F32),
        ("blk.%d.ffn_gate.weight", T_TQ2_0),
        ("blk.%d.ffn_up.weight", T_TQ2_0),
        ("blk.%d.ffn_down.weight", T_TQ2_0),
    ]

    with open(args.gguf, "rb") as fin, open(model_path, "wb") as fout:
        # ---- header ----
        hdr = bytearray()
        hdr += b"MC4C"
        hdr += struct.pack("<i", 1)          # version
        hdr += struct.pack("<i", dim)
        hdr += struct.pack("<i", hidden_dim)
        hdr += struct.pack("<i", n_layers)
        hdr += struct.pack("<i", n_heads)
        hdr += struct.pack("<i", n_kv_heads)
        hdr += struct.pack("<i", vocab_size)
        hdr += struct.pack("<i", args.seq_len)
        hdr += struct.pack("<i", ctx_orig)
        hdr += struct.pack("<f", rms_eps)
        hdr += struct.pack("<f", emb_scale)
        hdr += struct.pack("<f", res_scale)
        hdr += struct.pack("<f", logit_scale)
        hdr += struct.pack("<f", 10000.0)    # rope_theta
        hdr += struct.pack("<32f", *rope_long)
        hdr += struct.pack("<32f", *rope_short)
        fout.write(hdr)

        table = []

        def copy_tensor(name):
            t = need(name)
            fin.seek(t["abs"])
            raw = fin.read(t["nbytes"])
            if len(raw) != t["nbytes"]:
                raise IOError("short read on %s" % name)
            fout.write(raw)
            table.append({"name": name, "type": t["type"], "dims": t["dims"],
                          "nbytes": t["nbytes"]})
            return t["nbytes"]

        n = copy_tensor("token_embd.weight")
        for il in range(n_layers):
            for pat, _ in layer_order:
                copy_tensor(pat % il)
        copy_tensor("output_norm.weight")

    total = os.path.getsize(model_path)
    weight_total = sum(e["nbytes"] for e in table)
    print("model.bin bytes=%d (header=%d weights=%d)" %
          (total, total - weight_total, weight_total))

    # ---- tokenizer.bin (karpathy llama2.c) ----
    tokens = kv["tokenizer.ggml.tokens"]
    scores = kv["tokenizer.ggml.scores"]
    tok_path = os.path.join(args.out, "tokenizer.bin")
    with open(tok_path, "wb") as ft:
        ft.write(struct.pack("<i", vocab_size))
        for i in range(vocab_size):
            s = float(scores[i]) if i < len(scores) else 0.0
            b = tokens[i]
            if isinstance(b, str):
                b = b.encode("utf-8")
            ft.write(struct.pack("<f", s))
            ft.write(struct.pack("<i", len(b)))
            ft.write(b)
    print("tokenizer.bin bytes=%d vocab=%d" % (os.path.getsize(tok_path), vocab_size))

    # ---- meta.json ----
    meta = {
        "magic": "MC4C", "version": 1, "format": "minicpm4-tq2_0",
        "dim": dim, "hidden_dim": hidden_dim, "n_layers": n_layers,
        "n_heads": n_heads, "n_kv_heads": n_kv_heads, "vocab_size": vocab_size,
        "seq_len": args.seq_len, "orig_ctx_len": ctx_orig,
        "rms_eps": rms_eps, "embedding_scale": emb_scale,
        "residual_scale": res_scale, "logit_scale": logit_scale,
        "rope_theta": 10000.0,
        "rope_long": rope_long, "rope_short": rope_short,
        "bos_id": int(kv.get("tokenizer.ggml.bos_token_id", 1)),
        "eos_id": int(kv.get("tokenizer.ggml.eos_token_id", 2)),
        "im_start_id": 73441, "im_end_id": 73440,
        "byte_token_min": 1089, "byte_token_max": 1344,
        "tq2_0": {"qk": TQ2_QK, "block_bytes": TQ2_BLOCK,
                  "layout": "qs[64] + fp16 d; for j in {0,32}: for l in 0..3: "
                            "for m in 0..31: q=(qs[j+m]>>(2l))&3; v=(q-1)*d"},
        "model_bin_bytes": total, "weight_bytes": weight_total,
        "tokenizer_bin_bytes": os.path.getsize(tok_path),
        "tensors": table,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as fm:
        json.dump(meta, fm, indent=1)
    print("meta.json written")


if __name__ == "__main__":
    main()
