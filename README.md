# bitcpm_dos — 在 DOS 上跑 MiniCPM4 0.5B（TQ2_0 2-bit）
# bitcpm_dos — Running MiniCPM4 0.5B (TQ2_0 2-bit) on DOS

[![DEMO](https://img.shields.io/badge/DEMO-Browser%20DOSBox--X-39a9ff)](https://yl01inve.github.io/bitcpm_dos/demo/)

本專案把 **MiniCPM4 0.5B CANN**（TQ2_0，2-bit ternary）量化模型轉成一個自帶
C 推理引擎的 DOS 執行檔，並用 **js-dos / DOSBox-X** 在瀏覽器裡真的跑起來。
This project converts the **MiniCPM4 0.5B CANN** quantised model (TQ2_0,
2-bit ternary) into a DOS executable with a self-contained C inference engine,
and really runs it inside the browser via **js-dos / DOSBox-X**.

DEMO: <https://yl01inve.github.io/bitcpm_dos/demo/>

---

## 這是什麼 / What it is

- `src/run.c`：一支 C89 風格、只依賴 `fseek/fread/malloc/libm` 的推論引擎，
  支援 MiniCPM4/Granite 架構、GQA、RMSNorm、LongRoPE、SPM BPE tokenizer、
  chat template、greedy / temperature / top-p 取樣。
- `build/M0.EXE`：用 DJGPP 編譯出的 32-bit DOS 執行檔（247,957 bytes），
  透過 CWSDPMI DPMI host 在 DOS 下存取 **XMS 擴展記憶體**。
- `demo/`：GitHub Pages 靜態網站，js-dos 啟動 DOSBox-X，把 243 MB 模型
  分批下載、sha1 驗證後注入模擬器檔案系統，然後執行 `M0.EXE` 問答。
- `convert/`：把 llama.cpp GGUF（`tq2_0`，tensor type 35）轉成 "MC4C"
  格式的 Python 轉換器。

---

## 模型 / The model

| | |
|---|---|
| Model | MiniCPM4-0.5B-CANN |
| Original | OpenBMB MiniCPM4 (Apache-2.0) |
| Quantisation | TQ2_0, ternary 2-bit (`QK_K=256`, 66-byte block: `uint8 qs[64]; fp16 d;`) |
| Sizes | dim=1024, hidden=4096, layers=24, heads=16, kv=2, vocab=73448 |
| Converted | `model.bin` 243,077,436 B (316 B header + 243,077,120 B weights) |
| Tokenizer | `tokenizer.bin` 1,087,734 B, karpathy llama2.c BPE format |

量化權重逐位元組（byte-for-byte）複製，dequant 公式與 mainline
llama.cpp `dequantize_row_tq2_0` 完全相同：`y = (q - 1) * d`，其中
`q ∈ {0,1,2}` 對應 trit `{-1,0,+1}`。`token_embd` 保留 F16，norm 保留 F32。
The quantised blocks are copied byte-for-byte; dequantisation matches mainline
llama.cpp `dequantize_row_tq2_0` exactly (`y = (q-1)*d`, trits `{-1,0,+1}`).
`token_embd` stays F16 and the norms stay F32.

---

## 轉換 / Conversion

```bash
python3 convert/gguf_to_minicpm_c.py
# model/bitcpm4-0.5b-tq2_0.gguf -> convert/out/{model.bin,tokenizer.bin,meta.json}
```

細節見 `convert/README.md`：MC4C header、每個 tensor 的 byte 檢查、
MiniCPM4 的 `embedding_scale` / `residual_scale = 1.4/sqrt(24)` /
`logit_scale = 4.0`（logits 乘 0.25）、以及 longrope 的 `rope_short`。
See `convert/README.md` for the MC4C header, the per-tensor byte audit, the
MiniCPM4 scales, and longrope.

---

## DOS / llama2.c 方法 / The DOS + llama2.c method

`src/run.c` 沿用 karpathy/llama2.c 的精神（單檔 C、`model.bin` + `tokenizer.bin`），
但改成 MiniCPM4 所需的部分：2-bit TQ2_0 dequant matmul、GQA、RoPE LongRoPE、
以及 chat template。DOS 版本用 DJGPP（`gcc` → 32-bit protected mode）編譯，
在 DOSBox-X 內先載入 `CWSDPMI.EXE` DPMI host，再執行 `M0.EXE`。
The engine follows the spirit of karpathy/llama2.c (single-file C, `model.bin`
+ `tokenizer.bin`) and adds what MiniCPM4 needs. The DOS build is compiled with
DJGPP and loaded under the CWSDPMI DPMI host inside DOSBox-X.

### XMS / 擴展記憶體 / Extended memory

DOS 的常規記憶體只有 640 KB，模型不可能放在那裡。所以：

- `dosbox.conf`：`[dosbox] memsize=768`、`[dos] xms=true`、`ems=true`。
- `run.c` 用 `fread` 把 243 MB 權重一次讀進一個 heap 配置；DJGPP 的
  `malloc` 向 CWSDPMI 要 **XMS / extended memory**，DOSBox-X 提供約
  **784,944 KB 實體**、最大連續區塊 **677,872 KB（≈678 MB）**。
- 啟動後量到：`DPMI free_pages=547384 KB largest_block=677872 KB`。

`run.c` loads the whole model with a single `fread` into one heap allocation;
DJGPP's `malloc` services it from extended (XMS) memory managed by CWSDPMI.

---

## 量測速度 / Measured speed

| Build | prefill | decode |
|---|---|---|
| Native x86-64 (`gcc -O2`) | ~2.1 tok/s | ~2.3 tok/s |
| DOSBox-X (reference run) | 0.0088 tok/s (≈113.6 s/token) | 0.0112 tok/s (≈89.7 s/token) |
| DOSBox-X (local headless Chrome) | 0.006 tok/s (2698.3 s / 17 tok) | 0.0084 tok/s (477.4 s / 4 tok) |
| DOSBox-X (live GitHub Pages, headless Chrome) | 0.007 tok/s (2378.1 s / 17 tok) | 0.0097 tok/s (413.3 s / 4 tok) |

DOSBox-X 一問一答（17-token prompt、greedy 4 tokens）約 **40–55 分鐘**，
瀏覽器 demo 會顯示下載進度、prefill 狀態與 decode 後的 tok/s。
A full Q&A under DOSBox-X takes roughly 40–55 minutes; the browser demo streams
the answer and shows the tok/s afterwards. 本機與線上的 headless Chrome 實跑證據在
`demo/evidence/`（`verify_final.png`、`live_final.png`、`*_stdout.txt`）。

---

## 問答範例 / Q&A sample

```
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant

prefill: 17 tokens in 1931.264 s = 0.009 tok/s
reply: Paris<|im_end|><|im_end|>
decode: 4 tokens in 358.681 s = 0.0112 tok/s
```

答案 / Answer: **Paris**

---

## Evidence / 實驗結果

Native x86-64 與 llama.cpp 在同一份 GGUF 上對照（tokenization、top-5、greedy
逐 token 相同），加上 DOSBox-X 實跑逐字稿與瀏覽器 demo 證據：
The native x86-64 engine matches llama.cpp on the same GGUF (identical
tokenization, top-5 and greedy tokens), with DOSBox-X transcripts and browser
evidence:

- `evidence/native/compare.txt` — native x86-64 `src/run.c` vs llama.cpp：
  tokenization、top-5 logits、greedy token 序列完全相同；native 量到
  **prefill ~1.6–2.1 tok/s、decode ~2.3–2.5 tok/s**。
- `evidence/native/run_native.txt` — native greedy / temperature 生成與計時。
- `evidence/native/tokens_native.txt`, `evidence/native/tokdump_llama.txt` —
  兩邊的 token dump（我們與 llama.cpp）。
- `evidence/qa.txt` — Q&A 範例（France → Paris）與驗證數字。
- `evidence/dos/qa_transcript.txt` — DOSBox-X `M0.EXE` 實跑逐字稿：
  prefill 17 tokens / 1931.264 s = **0.0088 tok/s**、
  decode 4 tokens / 358.681 s = **0.0112 tok/s**，答案 **Paris**。
- `evidence/dos/m0_transcript.txt`, `evidence/dos/quick_transcript.txt`,
  `evidence/dos/*.log`, `evidence/dos/screen.png` — 其他 DOS 執行與截圖。
- `native/tokdump.cpp` — 參考 token-dump harness（llama.cpp 移除 TQ2_0 後改用）。
- `demo/evidence/` — 本機與 GitHub Pages 的 headless Chrome 瀏覽器實跑證據
  （`verify_*` / `live_*` PNG 與 stdout）。

---

## 如何建置 / How to build

```bash
# 1) native (Linux)
gcc -O2 -std=c89 src/run.c -o build/run_native -lm
./build/run_native convert/out/model.bin -z convert/out/tokenizer.bin \
    --chat "What is the capital of France?" --greedy -n 4

# 2) DOS (needs DJGPP / i586-pc-msdosdjgpp-gcc on PATH)
i586-pc-msdosdjgpp-gcc -O2 src/run.c -o build/M0.EXE -lm
```

### 發佈 demo / Publish the demo

```bash
# split the 243 MB model into <100 MB parts + manifest
split -b 81025812 -d -a 1 convert/out/model.bin demo/model/model.bin.part
# zip the DOS program bundle (NO model inside)
(cd demo/bundle-src && zip -qr ../bitcpm.jsdos .)
# serve demo/ and verify
node demo/verify_local.mjs 100
```

Then push and enable GitHub Pages (branch `main`, folder `/`).

---

## Demo 如何運作 / How the browser demo works

1. 按 **Start**（避免瀏覽器 autoplay 限制）。
2. 下載 `demo/model/model.bin.part{0,1,2}`（各 81,025,812 B，<95 MB）並串接。
3. 用 `crypto.subtle` 驗證每個 part 與整體的 **SHA-1**
   (`83a9001c4f5ec98525bb6357531cb9adb60e7c0c`)。
4. 透過 js-dos v8 的 `initFs`（`Dos(...)` 搭配 `dosboxConf`）把
   `mnt/MODEL.BIN` 注入模擬器 FS，與 `demo/bitcpm.jsdos` 內的
   `M0.EXE` / `TOK.BIN` / `CWSDPMI.EXE` 一起在 DOSBox-X 開機時執行。
5. `ci.events().onStdout` 擷取 DOS console，解析 `prefill` / `reply` /
   `decode` 行並顯示在 overlay。

---

## 授權與致謝 / Licensing & attribution

- **karpathy/llama2.c** — MIT，本引擎的方法與 tokenizer 格式參考自此。
- **js-dos** (caiiiycuk) — GPL-2.0，`demo/jsdos-dist/` 內的播放器與
  DOSBox-X wasm。
- **MiniCPM4 / MiniCPM** (OpenBMB) — Apache-2.0，模型本身。
- **CWSDPMI** — 由 Charles W. Sandmann 釋出，可自由散布。
- **DOSBox-X** — GPL-2.0，透過 js-dos 的 wasm 後端使用。

本專案的原創程式碼（`src/run.c`、`convert/`、`demo/`）以 MIT 釋出。
Original code in this repo (`src/run.c`, `convert/`, `demo/`) is MIT.
