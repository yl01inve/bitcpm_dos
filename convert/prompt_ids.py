#!/usr/bin/env python3
"""Produce chat-template token ids for a question using convert/out/tokenizer.bin.

Mirrors the llama.cpp SPM tokenizer used by src/run.c:
  * space is escaped to U+2581 (UTF-8 e2 96 81)
  * add_space_prefix: a space is prepended before raw text that follows a
    special token (and at the very start)
  * specialised BPE merge, byte fallback via <0xXX> tokens

Usage: python3 convert/prompt_ids.py "What is the capital of France?"
"""
import struct
import sys

LM = b"\xe2\x96\x81"  # U+2581


def load_tokenizer(path):
    with open(path, "rb") as f:
        (vocab,) = struct.unpack("<i", f.read(4))
        toks, scores = [], []
        for _ in range(vocab):
            (sc,) = struct.unpack("<f", f.read(4))
            (n,) = struct.unpack("<i", f.read(4))
            toks.append(f.read(n))
            scores.append(sc)
    text2id = {}
    byte2tok = {}
    for i, t in enumerate(toks):
        text2id[t] = i
        if len(t) == 6 and t[:3] == b"<0x" and t[5:] == b">":
            byte2tok[int(t[3:5], 16)] = i
    return toks, scores, text2id, byte2tok


def bpe(escaped, text2id, scores, byte2tok):
    n = len(escaped)
    sym = []  # [start, len]
    i = 0
    while i < n:
        c = escaped[i]
        l = 1 if c < 0x80 else (2 if c < 0xE0 else (3 if c < 0xF0 else 4))
        l = min(l, n - i)
        sym.append([i, l])
        i += l
    while True:
        best_s, bi, bj = None, None, None
        for a in range(len(sym) - 1):
            if sym[a][1] == 0:
                continue
            b = a + 1
            while b < len(sym) and sym[b][1] == 0:
                b += 1
            if b >= len(sym):
                break
            s, ln = sym[a][0], sym[a][1] + sym[b][1]
            tid = text2id.get(escaped[s:s + ln])
            if tid is not None and (best_s is None or scores[tid] > best_s):
                best_s, bi, bj = scores[tid], a, b
        if bi is None:
            break
        sym[bi][1] += sym[bj][1]
        sym[bj][1] = 0
    out = []
    for s, ln in sym:
        if ln == 0:
            continue
        text = escaped[s:s + ln]
        tid = text2id.get(text)
        if tid is not None:
            out.append(tid)
        else:
            for byte in text:
                out.append(byte2tok[byte])
    return out


def encode_seg(text, lead, text2id, scores, byte2tok):
    esc = (LM if lead else b"") + text.replace(b" ", LM)
    return bpe(esc, text2id, scores, byte2tok)


def chat_ids(question, tok):
    toks, scores, text2id, byte2tok = tok
    bos = text2id[b"<s>"]
    ims = text2id[b"<|im_start|>"]
    ime = text2id[b"<|im_end|>"]
    ids = [bos, ims]
    ids += encode_seg(("user\n" + question).encode(), 1, text2id, scores, byte2tok)
    ids += [ime]
    ids += encode_seg(b"\n", 1, text2id, scores, byte2tok)
    ids += [ims]
    ids += encode_seg(b"assistant\n", 1, text2id, scores, byte2tok)
    return ids


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "What is the capital of France?"
    path = sys.argv[2] if len(sys.argv) > 2 else "convert/out/tokenizer.bin"
    tok = load_tokenizer(path)
    print(" ".join(str(i) for i in chat_ids(q, tok)))
