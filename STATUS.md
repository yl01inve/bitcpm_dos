# STATUS — bitcpm-dos Task 26

## Goal
MiniCPM4 0.5B (TQ2_0) inference engine: GGUF->portable C converter, native x86-64
validation vs llama.cpp, then DOS (DJGPP) build under DOSBox-X, produce Q&A.

## Verified facts (from recon)
- arch minicpm, n_layer=24 n_embd=1024 n_ff=4096 n_head=16 n_head_kv=2
- ctx 32768, rms_eps=1e-5, longrope (factors F32[32] long+short)
- scales: embedding_scale=12.0, residual_scale=0.2857738137245178, logit_scale=4.0
- vocab 73448, bos=1 eos=73440, im_start=73441, im_end=73440
- token_embd F16 [1024,73448] tied output; no output.weight
- TQ2_0 block = 256 weights -> 64 B packed + 2 B fp16 scale = 66 B
- js-dos 8.3.3 dosboxX, memsize=768, xms=true; ~6 M MAC/s dequant

## Progress log (append-only)
- [start] wrote STATUS.md

## Key verified details (inspected sources)
- GGUF tensor type id 35 = mainline TQ2_0 (QK=256, 66 B/block: qs[64] + fp16 d)
- dequant (mainline llama.cpp ggml-quants.c dequantize_row_tq2_0):
    q=2bit code in {0,1,2}; value=(q-1)*d -> {-1,0,+1}; d=fp16 scale=amax
    byte layout: for j in 0,32: for l in 0..3: for m in 0..31: q=(qs[j+m]>>(2l))&3
- MINICPM uses LLAMA_ROPE_TYPE_NORM (adjacent pairs), n_rot=head_dim=64
- build_minicpm.cpp: inp*=12.0 ; scale_res=1.4/sqrt(24)=0.2857738 on attn & ffn
  branch before add ; logits *= 256/1024 = 0.25 = 1/logit_scale (metadata 4.0)
- attention kq scale = 1/sqrt(head_dim)=0.125
- rope long/short factors (identical in this model): see convert
- tokenizer: tokenizer.ggml.model=llama => SPM; add_space_prefix=true;
  space escaped to U+2581; byte tokens kept as literal "<0xXX>" (type 6)
- ffn_down dims [4096,1024]; gate/up [1024,4096]
- data section starts at 1690208; weights total 243077376 B
- [started llama-cli build in background]

## Phase B progress
- src/run.c written (~730 lines): MC4C loader, fp16, TQ2_0 dequant matmul,
  F16 tied lm_head, RMSNorm, GQA+RoPE(longrope short factors), MiniCPM4 scales,
  greedy/temp/top-p sampling, SPM BPE tokenizer, chat template builder.
- Fixed heap overflow in tokenizer_load (needed 1 NUL per token).
- Native gcc -O2 -std=c89 clean.
- Native greedy first token for chat "What is the capital of France?" = "Par"
  (id 3837, logit 14.02); top2 "The". -> looks correct, prefill ~2.3 tok/s.
- ikcheck llama.cpp CANNOT load tensor type 35 (mainline TQ2_0) -> using
  temp/work1/A/llama-std (mainline, supports tq2_0 + minicpm) as reference.
- NOTE llama-std minicpm uses granite graph; f_logit_scale read from metadata
  (4.0) -> need to confirm it applies 1/f_logit_scale like ikcheck (0.25).

## Phase C progress
- gcc native: clean; coherent output.
  greedy: "Paris" ; temp0.8: "Paris is the capital city of France. It is
  located in the northern part of the country, on the Seine River."
  native prefill ~1.6-2.4 tok/s, decode ~2.27 tok/s.
- DJGPP: build/M0.EXE = 247,957 B (compiled WITHOUT -std=c89 because that
  hides djgpp __dpmi types; code is still C89).
- jsdos/m0 bundle + jsdos/run_m0.mjs harness created (dosboxX memsize=768).
- DOS run started (background).

## Phase D progress
- DOSBox-X run in progress.

## Phase C RESULT: PASS
- llama-std tooldump (build/tokdump) on same GGUF + same fixed chat prompt:
  tokens identical (17): 1 73441 3060 5 5856 1410 1358 8107 1379 8360 74 73440 59320 5 73441 16434 5
  top5 identical ids: 3837/2219/5/59376/59399; logits within ~0.07
  greedy identical: Par, is, im_end, im_end, ...
- ours top5: 3837(14.0246) 2219(12.7755) 5(11.2718) 59376(10.1997) 59399(9.6314)
- evidence/native/{tokdump_llama.txt,compare.txt,run_native.txt}
- native prefill ~2.0 tok/s decode ~2.27-2.55 tok/s
- NOTE: `llama cli -p` double-templates via jinja; used tooldump API instead.

## Phase A evidence
- model.bin = 243,077,436 B (316 hdr + 243,077,120 weights) ~243 MB
- tokenizer.bin = 1,087,734 B, vocab 73,448
- 218 tensors, 0 per-tensor nbytes mismatches (49 F32[1024], 48 TQ2[1024,1024],
  48 TQ2[1024,128], 48 TQ2[1024,4096], 24 TQ2[4096,1024], 1 F16[1024,73448])
- convert/README.md documents TQ2_0 layout + scales + longrope
- convert/prompt_ids.py reproduces chat token ids exactly

## Phase D progress
- tiny DOS test (dosboxX memsize=768, xms=true): works; after loading 243MB
  model: free_pages=547384 KB, largest_block=677872 KB, total_phys=784944 KB
- M0.EXE quick bench prompt "hi" (greedy -n 2):
  prefill 2 tok in 286.3 s (143 s/tok, cold), decode 2 tok in 142.3 s (71 s/tok)
- full Q&A DOS run started 03:50 (chat France, greedy -n 4).

## Phase D RESULT: PASS
- DOSBox-X (dosboxX, memsize=768, xms=true) ran build/M0.EXE on the real model.
  After load: free_pages=547384 KB, largest_block=677872 KB, total_phys=784944 KB.
  Q&A chat (France) greedy -n 4:
    prefill: 17 tokens in 1931.264 s = 0.0088 tok/s
    decode :  4 tokens in  358.681 s = 0.0112 tok/s
    reply  : "Paris<|im_end|><|im_end|>"
  transcript evidence/dos/qa_transcript.txt, screen.png

## Phase E RESULT: PASS
- evidence/qa.txt: Q "What is the capital of France?" -> A "Paris".

## Phase F progress (browser demo + publish)
- demo/model: split model.bin into 3 parts x 81,025,812 B (<95 MB) +
  manifest.json (full sha1 83a9001c4f5ec98525bb6357531cb9adb60e7c0c),
  tokenizer.bin copied as-is.
- demo/bitcpm.jsdos: 698,373 B zip (M0.EXE, TOK.BIN, CWSDPMI, dosbox.conf
  memsize=768 xms/ems=true, autoexec runs the France chat greedy -n 4).
- demo/jsdos-dist: js-dos 8.3.3 runtime (wasm + player), .map/.symbols removed.
- demo/index.html: Start button -> fetch 3 parts w/ progress -> sha1 verify ->
  Dos() dosboxX with dosboxConf + initFs [bundle bytes, mnt/MODEL.BIN] ->
  onStdout parses prefill/reply/decode and streams the answer.
- IMPORTANT js-dos v8 finding: `initFs` option is ONLY honoured when
  `dosboxConf` is passed (not with `url`). Fixed by passing dosboxConf +
  initFs (bundle bytes + model file).
- Local headless (puppeteer) run started; reached model-mapped-in-XMS in 32 s,
  prefill running. Full Q&A ~38 min expected.

## Phase F RESULT: PASS (local headless)
- Headless Chrome (puppeteer 26) + local static server served demo/.
- Start -> fetched 3 parts with progress -> sha1 ok -> Dos() dosboxX
  memsize=768 xms/ems=true -> initFs injected mnt/MODEL.BIN -> autoexec.
- stdout: mem after model load (largest_block=677872 KB),
  loaded model, tokenizer, then:
    prefill: 17 tokens in 2698.297 s = 0.006 tok/s
    reply: Paris<|im_end|><|im_end|>
    decode: 4 tokens in 477.418 s = 0.0084 tok/s
- overlay showed Q -> A "Paris" and both tok/s lines. verified=true.
- evidence: demo/evidence/verify_final.png, verify_stdout.txt,
  verify_300s..3000s.png (mid-run proof).
- Cosmetic fix after the run: guard decode-line rendering against repeats.
- repo created: https://github.com/yl01inve/bitcpm_dos (public).

## Phase F: LIVE headless verification (published Pages) PASS
- https://yl01inve.github.io/bitcpm_dos/demo/ loaded in headless Chrome,
  Start clicked; live model download -> sha1 -> DOSBox-X -> XMS.
    prefill: 17 tokens in 2378.132 s = 0.007 tok/s
    reply: Paris<|im_end|><|im_end|>
    decode: 4 tokens in 413.297 s = 0.0097 tok/s
  LIVE DONE at 2833 s: answer=Paris, verified=true.
- evidence: demo/evidence/live_final.png, live_stdout.txt, live_300..1200s.png.
- Live part0 sha1 = 558aa4f4... (matches), bundle + manifest live sha1 match local.
- Overlay decode-line idempotency fix applied + unit-tested via feed() hook.
- Repo: https://github.com/yl01inve/bitcpm_dos commit 3414634 (fix commit next).
