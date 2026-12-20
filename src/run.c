/*
 * run.c -- portable inference engine for MiniCPM4 0.5B (TQ2_0) in the
 *          "MC4C" format produced by convert/gguf_to_minicpm_c.py.
 *
 * C89-friendly.  Uses only fseek/fread, malloc, sqrt/exp/atan (libm).
 *
 * Layout written by the converter (little endian):
 *   header: magic "MC4C", int32 version, dim, hidden_dim, n_layers, n_heads,
 *           n_kv_heads, vocab_size, seq_len, orig_ctx_len,
 *           float rms_eps, embedding_scale, residual_scale, logit_scale,
 *           rope_theta, float rope_long[32], float rope_short[32]
 *   weights: token_embd F16 [dim,vocab]; per layer:
 *           attn_norm F32, attn_q TQ2, attn_k TQ2, attn_v TQ2,
 *           attn_output TQ2, ffn_norm F32, ffn_gate TQ2, ffn_up TQ2,
 *           ffn_down TQ2; then output_norm F32.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

#define TQ2_QK 256
#define TQ2_BLOCK 66
#define HEAD_ROPE_MAX 64

/* ------------------------------------------------------------------ */
/* model configuration + weights                                      */
/* ------------------------------------------------------------------ */
typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads;
    int vocab_size, seq_len, orig_ctx_len;
    float rms_eps, emb_scale, res_scale, logit_scale, rope_theta;
    float rope_long[32], rope_short[32];
} Config;

typedef struct {
    float *attn_norm;
    u8 *wq, *wk, *wv, *wo;
    float *ffn_norm;
    u8 *wg, *wu, *wd;
} Layer;

typedef struct {
    Config c;
    u16 *tok_embd;      /* F16 [dim*vocab] */
    Layer *layers;
    float *out_norm;
    char *wdata;        /* single big allocation */
    long wbytes;
} Model;

static double now_seconds(void) {
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

/* ---- IEEE half -> float (no libm) ---- */
static float fp16_to_f32(u16 h) {
    union { u32 i; float f; } u;
    u32 sign = (u32)(h & 0x8000) << 16;
    u32 exp  = (h >> 10) & 0x1F;
    u32 mant = h & 0x3FF;
    if (exp == 0) {
        if (mant == 0) {
            u.i = sign;
        } else {
            int shift = 0;
            u32 m = mant;
            while (!(m & 0x400)) { m <<= 1; shift++; }
            m &= 0x3FF;
            u.i = sign | ((u32)(113 - shift) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u.i = sign | 0x7F800000u | (mant << 13);
    } else {
        u.i = sign | ((exp + 112) << 23) | (mant << 13);
    }
    return u.f;
}

/* ------------------------------------------------------------------ */
/* TQ2_0 dequant matmul:  y[o] = sum_i deq(W[o,i]) * x[i]             */
/* W has n_out rows, n_in cols; n_in must be a multiple of 256.        */
/* Exact block order from mainline llama.cpp dequantize_row_tq2_0.     */
/* ------------------------------------------------------------------ */
static void matmul_tq2(float *y, const u8 *w, const float *x,
                       int n_out, int n_in) {
    int nblk = n_in / TQ2_QK;
    int r, b, j, l, m, idx;
    const u8 *p = w;
    for (r = 0; r < n_out; r++) {
        float acc = 0.0f;
        for (b = 0; b < nblk; b++) {
            const u8 *qs = p;
            const float *xr = x + b * TQ2_QK;
            float d = fp16_to_f32((u16)(qs[64] | (qs[65] << 8)));
            idx = 0;
            for (j = 0; j < 64; j += 32) {
                for (l = 0; l < 4; l++) {
                    int sh = 2 * l;
                    for (m = 0; m < 32; m++) {
                        int q = (qs[j + m] >> sh) & 3;
                        acc += (float)(q - 1) * d * xr[idx];
                        idx++;
                    }
                }
            }
            p += TQ2_BLOCK;
        }
        y[r] = acc;
    }
}

/* F16 matmul: y[o] = sum_i fp16(W[o,i]) * x[i] */
static void matmul_f16(float *y, const u16 *w, const float *x,
                       int n_out, int n_in) {
    int r, i;
    for (r = 0; r < n_out; r++) {
        const u16 *wr = w + (long)r * n_in;
        float acc = 0.0f;
        for (i = 0; i < n_in; i++) acc += fp16_to_f32(wr[i]) * x[i];
        y[r] = acc;
    }
}

/* ------------------------------------------------------------------ */
/* basic nn ops                                                        */
/* ------------------------------------------------------------------ */
static void rmsnorm(float *o, const float *x, const float *w,
                    int n, float eps) {
    float ss = 0.0f, sc;
    int i;
    for (i = 0; i < n; i++) ss += x[i] * x[i];
    ss = ss / (float)n + eps;
    sc = 1.0f / (float)sqrt(ss);
    for (i = 0; i < n; i++) o[i] = w[i] * x[i] * sc;
}

static float silu(float x) {
    return x / (1.0f + (float)exp(-x));
}

static void softmax(float *x, int n) {
    float mx = x[0], sum = 0.0f;
    int i;
    for (i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    for (i = 0; i < n; i++) { x[i] = (float)exp(x[i] - mx); sum += x[i]; }
    for (i = 0; i < n; i++) x[i] /= sum;
}

/* ------------------------------------------------------------------ */
/* weight loading                                                      */
/* ------------------------------------------------------------------ */
static int tq2_bytes(int n_elems) { return (n_elems / TQ2_QK) * TQ2_BLOCK; }

static void die(const char *msg) {
    fprintf(stderr, "error: %s\n", msg);
    exit(1);
}

/* Load the whole model.bin; build pointers into one contiguous buffer. */
static void model_load(Model *m, const char *path) {
    FILE *f = fopen(path, "rb");
    char magic[4];
    long hdr, need, got, off;
    int i, ver;
    Config *c = &m->c;

    if (!f) die("cannot open model.bin");
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "MC4C", 4) != 0)
        die("bad magic");
    if (fread(&ver, 4, 1, f) != 1 || ver != 1) die("bad version");
    if (fread(&c->dim, 4, 1, f) != 1) die("hdr dim");
    if (fread(&c->hidden_dim, 4, 1, f) != 1) die("hdr hidden");
    if (fread(&c->n_layers, 4, 1, f) != 1) die("hdr nlayers");
    if (fread(&c->n_heads, 4, 1, f) != 1) die("hdr nheads");
    if (fread(&c->n_kv_heads, 4, 1, f) != 1) die("hdr nkv");
    if (fread(&c->vocab_size, 4, 1, f) != 1) die("hdr vocab");
    if (fread(&c->seq_len, 4, 1, f) != 1) die("hdr seq");
    if (fread(&c->orig_ctx_len, 4, 1, f) != 1) die("hdr ctx");
    if (fread(&c->rms_eps, 4, 1, f) != 1) die("hdr eps");
    if (fread(&c->emb_scale, 4, 1, f) != 1) die("hdr emb");
    if (fread(&c->res_scale, 4, 1, f) != 1) die("hdr res");
    if (fread(&c->logit_scale, 4, 1, f) != 1) die("hdr logit");
    if (fread(&c->rope_theta, 4, 1, f) != 1) die("hdr rope");
    if (fread(c->rope_long, 4, 32, f) != 32) die("hdr rl");
    if (fread(c->rope_short, 4, 32, f) != 32) die("hdr rs");
    hdr = ftell(f);
    fseek(f, 0, SEEK_END);
    need = ftell(f) - hdr;
    fseek(f, hdr, SEEK_SET);

    m->wdata = (char *)malloc((size_t)need);
    if (!m->wdata) die("cannot malloc weights");
    got = (long)fread(m->wdata, 1, (size_t)need, f);
    if (got != need) die("short read weights");
    fclose(f);
    m->wbytes = need;

    off = 0;
    m->tok_embd = (u16 *)(m->wdata + off);
    off += (long)c->dim * c->vocab_size * 2;
    m->layers = (Layer *)calloc((size_t)c->n_layers, sizeof(Layer));
    if (!m->layers) die("calloc layers");
    for (i = 0; i < c->n_layers; i++) {
        Layer *L = &m->layers[i];
        int hd = c->dim / c->n_heads;
        int nkv = c->n_kv_heads * hd;
        L->attn_norm = (float *)(m->wdata + off); off += (long)c->dim * 4;
        L->wq = (u8 *)(m->wdata + off); off += tq2_bytes(c->dim * c->dim);
        L->wk = (u8 *)(m->wdata + off); off += tq2_bytes(c->dim * nkv);
        L->wv = (u8 *)(m->wdata + off); off += tq2_bytes(c->dim * nkv);
        L->wo = (u8 *)(m->wdata + off); off += tq2_bytes(c->dim * c->dim);
        L->ffn_norm = (float *)(m->wdata + off); off += (long)c->dim * 4;
        L->wg = (u8 *)(m->wdata + off); off += tq2_bytes(c->dim * c->hidden_dim);
        L->wu = (u8 *)(m->wdata + off); off += tq2_bytes(c->dim * c->hidden_dim);
        L->wd = (u8 *)(m->wdata + off); off += tq2_bytes(c->hidden_dim * c->dim);
    }
    m->out_norm = (float *)(m->wdata + off); off += (long)c->dim * 4;
    if (getenv("DBG")) { int z; fprintf(stderr, "[dbg] raw t0:"); for (z=0;z<4;z++) fprintf(stderr, " %04x", m->tok_embd[z]); fprintf(stderr, " t5:"); for (z=0;z<4;z++) fprintf(stderr, " %04x", m->tok_embd[5*c->dim+z]); fprintf(stderr, "\n"); }
    if (off != need)
        fprintf(stderr, "warn: consumed %ld of %ld weight bytes\n", off, need);
}

typedef struct { const char *s; int id; } TokIdx;

static int tokidx_cmp(const void *pa, const void *pb) {
    const TokIdx *a = (const TokIdx *)pa;
    const TokIdx *b = (const TokIdx *)pb;
    return strcmp(a->s, b->s);
}

/* ------------------------------------------------------------------ */
/* tokenizer (llama2.c file) + SPM BPE encode                          */
/* ------------------------------------------------------------------ */
typedef struct {
    int vocab_size;
    char **tok;
    float *score;
    TokIdx *sorted;
    int byte2tok[256];
    int bos, eos, im_start, im_end;
    int max_tok_len;
    char *store;        /* token byte storage */
} Tokenizer;

static void tokenizer_load(Tokenizer *t, const char *path) {
    FILE *f = fopen(path, "rb");
    long fsz;
    int i;
    long store_sz, off = 0;
    if (!f) die("cannot open tokenizer.bin");
    fseek(f, 0, SEEK_END); fsz = ftell(f); fseek(f, 0, SEEK_SET);
    if (fread(&t->vocab_size, 4, 1, f) != 1) die("tok vocab");
    store_sz = fsz - 4 - 8L * t->vocab_size;
    if (store_sz < 0) die("tok size");
    /* sum(token length) + one NUL per token */
    t->store = (char *)malloc((size_t)store_sz + (size_t)t->vocab_size + 1);
    t->tok = (char **)malloc(sizeof(char *) * t->vocab_size);
    t->score = (float *)malloc(sizeof(float) * t->vocab_size);
    t->sorted = (TokIdx *)malloc(sizeof(TokIdx) * t->vocab_size);
    if (!t->store || !t->tok || !t->score || !t->sorted) die("tok malloc");
    for (i = 0; i < 256; i++) t->byte2tok[i] = -1;
    t->max_tok_len = 0;
    for (i = 0; i < t->vocab_size; i++) {
        float sc; int len;
        if (fread(&sc, 4, 1, f) != 1) die("tok score");
        if (fread(&len, 4, 1, f) != 1) die("tok len");
        t->score[i] = sc;
        t->tok[i] = t->store + off;
        if (fread(t->store + off, 1, (size_t)len, f) != (size_t)len) die("tok bytes");
        t->store[off + len] = 0;
        off += len + 1;
        if (len > t->max_tok_len) t->max_tok_len = len;
        t->sorted[i].s = t->tok[i];
        t->sorted[i].id = i;
        if (len == 6 && t->tok[i][0] == '<' && t->tok[i][1] == '0' &&
            t->tok[i][2] == 'x' && t->tok[i][5] == '>') {
            int hi = t->tok[i][3], lo = t->tok[i][4], v;
            hi = (hi <= '9') ? hi - '0' : (hi | 32) - 'a' + 10;
            lo = (lo <= '9') ? lo - '0' : (lo | 32) - 'a' + 10;
            v = hi * 16 + lo;
            if (v >= 0 && v < 256 && t->byte2tok[v] < 0) t->byte2tok[v] = i;
        }
    }
    fclose(f);
    qsort(t->sorted, (size_t)t->vocab_size, sizeof(TokIdx), tokidx_cmp);
}

static int text_to_token(const Tokenizer *t, const char *s) {
    int lo = 0, hi = t->vocab_size - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int c = strcmp(s, t->sorted[mid].s);
        if (c == 0) return t->sorted[mid].id;
        if (c < 0) hi = mid - 1; else lo = mid + 1;
    }
    return -1;
}

static int utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

/* escaped text: spaces already U+2581.  Appends ids to out. */
static void bpe_encode_escaped(const Tokenizer *t, const char *esc, int n,
                               int *out, int *nout, int maxout) {
    int *sstart = (int *)malloc(sizeof(int) * (n + 1));
    int *slen = (int *)malloc(sizeof(int) * (n + 1));
    int nsym = 0, i, off = 0;
    char *buf = (char *)malloc((size_t)t->max_tok_len * 2 + 8);
    char *tmp = (char *)malloc((size_t)n + 8);
    if (!sstart || !slen || !buf || !tmp) die("bpe malloc");
    while (off < n) {
        int l = utf8_len((unsigned char)esc[off]);
        if (off + l > n) l = n - off;
        sstart[nsym] = off; slen[nsym] = l; nsym++;
        off += l;
    }
    for (;;) {
        float best = -1e30f; int bi = -1, bj = -1;
        for (i = 0; i < nsym; i++) {
            int j;
            if (slen[i] == 0) continue;
            j = i + 1; while (j < nsym && slen[j] == 0) j++;
            if (j >= nsym) break;
            memcpy(buf, esc + sstart[i], (size_t)(slen[i] + slen[j]));
            buf[slen[i] + slen[j]] = 0;
            {
                int id = text_to_token(t, buf);
                if (id >= 0 && t->score[id] > best) {
                    best = t->score[id]; bi = i; bj = j;
                }
            }
        }
        if (bi < 0) break;
        slen[bi] += slen[bj];
        slen[bj] = 0;
    }
    for (i = 0; i < nsym; i++) {
        int k;
        if (slen[i] == 0) continue;
        memcpy(tmp, esc + sstart[i], (size_t)slen[i]);
        tmp[slen[i]] = 0;
        k = text_to_token(t, tmp);
        if (k >= 0) {
            if (*nout < maxout) out[(*nout)++] = k;
        } else {
            int b;
            for (b = 0; b < slen[i]; b++) {
                int bt = t->byte2tok[(unsigned char)tmp[b]];
                if (*nout < maxout) out[(*nout)++] = (bt >= 0 ? bt : 0);
            }
        }
    }
    free(sstart); free(slen); free(buf); free(tmp);
}

/* raw text -> tokens; add_lead_space emulates SPM add_space_prefix. */
static void tokenizer_encode(const Tokenizer *t, const char *text,
                             int add_lead_space, int add_bos,
                             int *out, int *nout, int maxout) {
    int n = (int)strlen(text);
    char *esc = (char *)malloc((size_t)n * 3 + 8);
    int e = 0, i;
    if (!esc) die("enc malloc");
    if (add_lead_space) { esc[e++] = (char)0xE2; esc[e++] = (char)0x96; esc[e++] = (char)0x81; }
    for (i = 0; i < n; i++) {
        if (text[i] == ' ') { esc[e++] = (char)0xE2; esc[e++] = (char)0x96; esc[e++] = (char)0x81; }
        else esc[e++] = text[i];
    }
    if (add_bos) out[(*nout)++] = t->bos;
    bpe_encode_escaped(t, esc, e, out, nout, maxout);
    free(esc);
}

/* ------------------------------------------------------------------ */
/* inference state (KV cache + scratch)                                */
/* ------------------------------------------------------------------ */
typedef struct {
    int dim, hidden, n_layers, n_heads, n_kv_heads, hd, n_kv, vocab, seq_len;
    float *kcache;   /* [n_layers*seq_len*n_kv] */
    float *vcache;
    float *cosT, *sinT;  /* [seq_len*(hd/2)] */
    float *x, *xn, *q, *k, *v, *attn, *gate, *up, *act, *ffn;
    float *scores;
    float *logits;
} State;

static void state_init(State *s, const Model *m) {
    const Config *c = &m->c;
    s->dim = c->dim; s->hidden = c->hidden_dim; s->n_layers = c->n_layers;
    s->n_heads = c->n_heads; s->n_kv_heads = c->n_kv_heads;
    s->hd = c->dim / c->n_heads;
    s->n_kv = c->n_kv_heads * s->hd;
    s->vocab = c->vocab_size; s->seq_len = c->seq_len;
    s->kcache = (float *)calloc((size_t)c->n_layers * c->seq_len * s->n_kv, sizeof(float));
    s->vcache = (float *)calloc((size_t)c->n_layers * c->seq_len * s->n_kv, sizeof(float));
    s->cosT = (float *)malloc(sizeof(float) * c->seq_len * (s->hd / 2));
    s->sinT = (float *)malloc(sizeof(float) * c->seq_len * (s->hd / 2));
    s->x = (float *)malloc(sizeof(float) * c->dim);
    s->xn = (float *)malloc(sizeof(float) * c->dim);
    s->q = (float *)malloc(sizeof(float) * c->dim);
    s->k = (float *)malloc(sizeof(float) * s->n_kv);
    s->v = (float *)malloc(sizeof(float) * s->n_kv);
    s->attn = (float *)malloc(sizeof(float) * c->dim);
    s->gate = (float *)malloc(sizeof(float) * c->hidden_dim);
    s->up = (float *)malloc(sizeof(float) * c->hidden_dim);
    s->act = (float *)malloc(sizeof(float) * c->hidden_dim);
    s->ffn = (float *)malloc(sizeof(float) * c->dim);
    s->scores = (float *)malloc(sizeof(float) * c->seq_len);
    s->logits = (float *)malloc(sizeof(float) * c->vocab_size);
    if (!s->kcache || !s->vcache || !s->cosT || !s->sinT || !s->x || !s->xn ||
        !s->q || !s->k || !s->v || !s->attn || !s->gate || !s->up ||
        !s->act || !s->ffn || !s->scores || !s->logits) die("state malloc");
}

static void rope_table(State *s, const Config *c) {
    int pos, i, half = s->hd / 2;
    for (i = 0; i < half; i++) {
        float fr = (float)pow(c->rope_theta, -2.0f * (float)i / (float)s->hd);
        for (pos = 0; pos < s->seq_len; pos++) {
            float theta = (float)pos * fr / c->rope_short[i];
            s->cosT[pos * half + i] = (float)cos(theta);
            s->sinT[pos * half + i] = (float)sin(theta);
        }
    }
}

static void apply_rope(State *s, float *vec, int pos) {
    int i, half = s->hd / 2;
    const float *cc = s->cosT + pos * half;
    const float *ss = s->sinT + pos * half;
    for (i = 0; i < half; i++) {
        float x0 = vec[2 * i], x1 = vec[2 * i + 1];
        vec[2 * i]     = x0 * cc[i] - x1 * ss[i];
        vec[2 * i + 1] = x0 * ss[i] + x1 * cc[i];
    }
}

/* ------------------------------------------------------------------ */
/* forward pass for one token at position pos                          */
/* ------------------------------------------------------------------ */
static void forward(const Model *m, State *s, int token, int pos,
                    float *logits_out) {
    const Config *c = &m->c;
    int dim = s->dim, hidden = s->hidden, hd = s->hd, n_kv = s->n_kv;
    float kq = 1.0f / (float)sqrt((float)hd);
    int i, l, h, t, d, j;
    float *x = s->x, *xn = s->xn;

    for (i = 0; i < dim; i++)
        x[i] = fp16_to_f32(m->tok_embd[(long)token * dim + i]) * c->emb_scale;

    if (getenv("DBG")) {
        float ss = 0.0f; for (i = 0; i < dim; i++) ss += x[i] * x[i];
        fprintf(stderr, "[dbg] emb pos=%d tok=%d ss=%g x0=%g raw=%04x conv=%g\n", pos, token, ss, x[0], m->tok_embd[(long)token*dim], fp16_to_f32(m->tok_embd[(long)token*dim]));
    }

    for (l = 0; l < c->n_layers; l++) {
        const Layer *L = &m->layers[l];
        float *kc = s->kcache + (long)l * s->seq_len * n_kv;
        float *vc = s->vcache + (long)l * s->seq_len * n_kv;

        rmsnorm(xn, x, L->attn_norm, dim, c->rms_eps);
        matmul_tq2(s->q, L->wq, xn, dim, dim);
        matmul_tq2(s->k, L->wk, xn, n_kv, dim);
        matmul_tq2(s->v, L->wv, xn, n_kv, dim);
        for (h = 0; h < c->n_heads; h++) apply_rope(s, s->q + h * hd, pos);
        for (h = 0; h < c->n_kv_heads; h++) apply_rope(s, s->k + h * hd, pos);
        for (j = 0; j < n_kv; j++) {
            kc[(long)pos * n_kv + j] = s->k[j];
            vc[(long)pos * n_kv + j] = s->v[j];
        }
        /* GQA attention, one query head at a time */
        for (h = 0; h < c->n_heads; h++) {
            const float *qh = s->q + h * hd;
            int kh = h / (c->n_heads / c->n_kv_heads);
            const float *kbase = kc + kh * hd;
            const float *vbase = vc + kh * hd;
            for (t = 0; t <= pos; t++) {
                const float *kt = kbase + (long)t * n_kv;
                float acc = 0.0f;
                for (d = 0; d < hd; d++) acc += qh[d] * kt[d];
                s->scores[t] = acc * kq;
            }
            softmax(s->scores, pos + 1);
            for (d = 0; d < hd; d++) {
                float acc = 0.0f;
                for (t = 0; t <= pos; t++)
                    acc += s->scores[t] * vbase[(long)t * n_kv + d];
                s->attn[h * hd + d] = acc;
            }
        }
        matmul_tq2(s->ffn, L->wo, s->attn, dim, dim);
        for (i = 0; i < dim; i++) x[i] += c->res_scale * s->ffn[i];

        rmsnorm(xn, x, L->ffn_norm, dim, c->rms_eps);
        matmul_tq2(s->gate, L->wg, xn, hidden, dim);
        matmul_tq2(s->up, L->wu, xn, hidden, dim);
        for (i = 0; i < hidden; i++) s->act[i] = silu(s->gate[i]) * s->up[i];
        matmul_tq2(s->ffn, L->wd, s->act, dim, hidden);
        for (i = 0; i < dim; i++) x[i] += c->res_scale * s->ffn[i];
        if (getenv("DBG")) {
            float ss = 0.0f; for (i = 0; i < dim; i++) ss += x[i] * x[i];
            fprintf(stderr, "[dbg] layer %d ss=%g x0=%g\n", l, ss, x[0]);
        }
    }

    rmsnorm(xn, x, m->out_norm, dim, c->rms_eps);
    matmul_f16(logits_out, m->tok_embd, xn, s->vocab, dim);
    {
        float ls = (c->logit_scale != 0.0f) ? (1.0f / c->logit_scale) : 1.0f;
        for (i = 0; i < s->vocab; i++) logits_out[i] *= ls;
    }
}

/* ------------------------------------------------------------------ */
/* sampling                                                            */
/* ------------------------------------------------------------------ */
static int argmax_v(const float *x, int n) {
    int i, bi = 0;
    for (i = 1; i < n; i++) if (x[i] > x[bi]) bi = i;
    return bi;
}

typedef struct { float p; int id; } ProbId;
static int probid_cmp(const void *pa, const void *pb) {
    const ProbId *a = (const ProbId *)pa, *b = (const ProbId *)pb;
    if (a->p < b->p) return 1;
    if (a->p > b->p) return -1;
    return 0;
}

static u32 rng_next(u32 *st) {
    *st = (*st) * 1664525u + 1013904223u;
    return (*st >> 8);
}

static int sample_token(const float *logits, int n, float temp, float top_p,
                        u32 *rng) {
    if (temp <= 0.0f) return argmax_v(logits, n);
    if (top_p >= 1.0f && temp == 1.0f) return argmax_v(logits, n);
    {
        float mx = logits[0];
        ProbId *pi = (ProbId *)malloc(sizeof(ProbId) * n);
        float sum = 0.0f, r, acc;
        int i, cut, chosen;
        if (!pi) die("sample malloc");
        for (i = 1; i < n; i++) if (logits[i] > mx) mx = logits[i];
        for (i = 0; i < n; i++) {
            pi[i].p = (float)exp((logits[i] - mx) / temp);
            pi[i].id = i;
            sum += pi[i].p;
        }
        for (i = 0; i < n; i++) pi[i].p /= sum;
        qsort(pi, (size_t)n, sizeof(ProbId), probid_cmp);
        if (top_p > 0.0f && top_p < 1.0f) {
            acc = 0.0f; cut = n;
            for (i = 0; i < n; i++) {
                acc += pi[i].p;
                if (acc >= top_p) { cut = i + 1; break; }
            }
            sum = 0.0f;
            for (i = 0; i < cut; i++) sum += pi[i].p;
            r = (float)(rng_next(rng) & 0xFFFFFF) / 16777216.0f * sum;
            acc = 0.0f; chosen = pi[0].id;
            for (i = 0; i < cut; i++) {
                acc += pi[i].p;
                if (r <= acc) { chosen = pi[i].id; break; }
                chosen = pi[i].id;
            }
        } else {
            r = (float)(rng_next(rng) & 0xFFFFFF) / 16777216.0f;
            acc = 0.0f; chosen = pi[0].id;
            for (i = 0; i < n; i++) {
                acc += pi[i].p;
                if (r <= acc) { chosen = pi[i].id; break; }
                chosen = pi[i].id;
            }
        }
        free(pi);
        return chosen;
    }
}

/* print the textual form of a token: <0xXX> -> byte, U+2581 -> space */
static void token_print(FILE *out, const Tokenizer *t, int id) {
    const char *s;
    int i, len;
    if (id < 0 || id >= t->vocab_size) return;
    s = t->tok[id];
    len = (int)strlen(s);
    if (len == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
        int hi = s[3], lo = s[4], v;
        hi = (hi <= '9') ? hi - '0' : (hi | 32) - 'a' + 10;
        lo = (lo <= '9') ? lo - '0' : (lo | 32) - 'a' + 10;
        v = hi * 16 + lo;
        fputc(v, out);
        return;
    }
    for (i = 0; i < len; ) {
        if (i + 2 < len && (unsigned char)s[i] == 0xE2 &&
            (unsigned char)s[i+1] == 0x96 && (unsigned char)s[i+2] == 0x81) {
            fputc(' ', out); i += 3;
        } else {
            fputc(s[i], out); i++;
        }
    }
}

#ifdef __DJGPP__
#include <dpmi.h>
#include <go32.h>
#endif

static void print_mem_info(const char *tag) {
#ifdef __DJGPP__
    __dpmi_free_mem_info info;
    if (__dpmi_get_free_memory_information(&info) == 0) {
        printf("%s: DPMI free_pages=%lu KB largest_block=%lu KB total_physical=%lu KB\n",
               tag,
               (unsigned long)info.total_number_of_free_pages * 4UL,
               (unsigned long)info.largest_available_free_block_in_bytes / 1024UL,
               (unsigned long)info.total_number_of_physical_pages * 4UL);
    } else {
        printf("%s: DPMI free mem info unavailable\n", tag);
    }
    printf("%s: go32 remaining physical=%lu KB virtual=%lu KB\n", tag,
           (unsigned long)(_go32_dpmi_remaining_physical_memory() / 1024UL),
           (unsigned long)(_go32_dpmi_remaining_virtual_memory() / 1024UL));
#else
    (void)tag;
#endif
}

/* ------------------------------------------------------------------ */
/* CLI                                                                 */
/* ------------------------------------------------------------------ */
static void print_topk(const Tokenizer *t, const float *logits, int n, int k) {
    int i;
    ProbId *pi = (ProbId *)malloc(sizeof(ProbId) * n);
    if (!pi) return;
    for (i = 0; i < n; i++) { pi[i].p = logits[i]; pi[i].id = i; }
    qsort(pi, (size_t)n, sizeof(ProbId), probid_cmp);
    for (i = 0; i < k && i < n; i++) {
        printf("  top%d id=%d logit=%.6f tok=\"", i + 1, pi[i].id, pi[i].p);
        token_print(stdout, t, pi[i].id);
        printf("\"\n");
    }
    free(pi);
}

static void build_chat_tokens(const Tokenizer *t, const char *q,
                              int *out, int *n, int maxout) {
    char *buf = (char *)malloc(strlen(q) + 32);
    int nn = 0;
    if (!buf) die("chat malloc");
    out[nn++] = t->bos;
    out[nn++] = t->im_start;
    sprintf(buf, "user\n%s", q);
    tokenizer_encode(t, buf, 1, 0, out, &nn, maxout);
    out[nn++] = t->im_end;
    tokenizer_encode(t, "\n", 1, 0, out, &nn, maxout);
    out[nn++] = t->im_start;
    tokenizer_encode(t, "assistant\n", 1, 0, out, &nn, maxout);
    *n = nn;
    free(buf);
}

int main(int argc, char **argv) {
    Model *m = (Model *)malloc(sizeof(Model));
    Tokenizer *t = (Tokenizer *)malloc(sizeof(Tokenizer));
    State *s = (State *)malloc(sizeof(State));
    const char *model_path = NULL, *tok_path = NULL;
    const char *text = NULL, *chatq = NULL;
    float temp = 0.8f, top_p = 0.8f;
    int ngen = 32, dump_tokens = 0, topk = 0, seed = 1234, i;
    u32 rng;
    int *ptoks = (int *)malloc(sizeof(int) * 4096);
    int ntok = 0;
    float *logits;
    double t0, t1, tpre, tdec;
    int cur, step, pos;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) ngen = atoi(argv[++i]);
        else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) text = argv[++i];
        else if (strcmp(argv[i], "--chat") == 0 && i + 1 < argc) chatq = argv[++i];
        else if (strcmp(argv[i], "--dump-tokens") == 0) dump_tokens = 1;
        else if (strcmp(argv[i], "--topk") == 0 && i + 1 < argc) topk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = atoi(argv[++i]);
        else if (strcmp(argv[i], "--greedy") == 0) temp = 0.0f;
        else if (argv[i][0] != '-' && !model_path) model_path = argv[i];
    }
    if (!model_path) { fprintf(stderr, "usage: run model.bin -z tokenizer.bin -i text | --chat q\n"); return 1; }
    if (!tok_path) tok_path = "tokenizer.bin";

    model_load(m, model_path);
    print_mem_info("mem after model load");
    tokenizer_load(t, tok_path);
    t->bos = 1; t->eos = 2;
    t->im_start = text_to_token(t, "<|im_start|>");
    t->im_end = text_to_token(t, "<|im_end|>");
    printf("loaded model: dim=%d hidden=%d layers=%d heads=%d kv=%d vocab=%d seq=%d\n",
           m->c.dim, m->c.hidden_dim, m->c.n_layers, m->c.n_heads,
           m->c.n_kv_heads, m->c.vocab_size, m->c.seq_len);
    printf("scales: emb=%g res=%.9g logit=%g rms_eps=%g\n",
           m->c.emb_scale, m->c.res_scale, m->c.logit_scale, m->c.rms_eps);
    printf("tokenizer: bos=%d eos=%d im_start=%d im_end=%d\n",
           t->bos, t->eos, t->im_start, t->im_end);

    if (chatq) build_chat_tokens(t, chatq, ptoks, &ntok, 4096);
    else if (text) { ntok = 0; tokenizer_encode(t, text, 1, 1, ptoks, &ntok, 4096); }
    else { fprintf(stderr, "need -i or --chat\n"); return 1; }

    if (dump_tokens) {
        printf("prompt tokens (%d):", ntok);
        for (i = 0; i < ntok; i++) printf(" %d", ptoks[i]);
        printf("\n");
        printf("detok: \"");
        for (i = 0; i < ntok; i++) token_print(stdout, t, ptoks[i]);
        printf("\"\n");
        return 0;
    }

    state_init(s, m);
    rope_table(s, &m->c);
    logits = s->logits;
    rng = (u32)seed;

    t0 = now_seconds();
    for (i = 0; i < ntok; i++) forward(m, s, ptoks[i], i, logits);
    t1 = now_seconds();
    tpre = t1 - t0;
    printf("prefill: %d tokens in %.3f s = %.3f tok/s\n", ntok, tpre, ntok / (tpre > 0 ? tpre : 1e-9));
    if (topk > 0) print_topk(t, logits, m->c.vocab_size, topk);

    pos = ntok;
    t0 = now_seconds();
    printf("reply: ");
    fflush(stdout);
    for (step = 0; step < ngen; step++) {
        cur = sample_token(logits, m->c.vocab_size, temp, top_p, &rng);
        token_print(stdout, t, cur);
        fflush(stdout);
        if (cur == t->eos) { step++; break; }
        if (step + 1 < ngen) { forward(m, s, cur, pos, logits); pos++; }
    }
    t1 = now_seconds();
    tdec = t1 - t0;
    printf("\n");
    printf("decode: %d tokens in %.3f s = %.4f tok/s\n", step, tdec, step / (tdec > 0 ? tdec : 1e-9));
    return 0;
}
