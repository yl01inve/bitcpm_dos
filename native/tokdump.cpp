// Ground-truth tokenizer + logits dump using llama-std libllama.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <string>

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: tokdump model.gguf 'prompt' [ngen]\n"); return 1; }
    const char * model_path = argv[1];
    std::string prompt = argv[2];
    int ngen = argc > 3 ? atoi(argv[3]) : 8;
    int nthr = argc > 4 ? atoi(argv[4]) : 8;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "load fail\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> toks(prompt.size() + 32);
    int n = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(),
                           toks.data(), (int)toks.size(), true, true);
    if (n < 0) { toks.resize(-n); n = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(),
                           toks.data(), (int)toks.size(), true, true); }
    toks.resize(n);
    printf("prompt tokens (%d):", n);
    for (int i = 0; i < n; i++) printf(" %d", toks[i]);
    printf("\n");

    std::vector<char> buf((size_t)prompt.size() * 8 + 4096);
    printf("detok: \"");
    for (int i = 0; i < n; i++) {
        int m = llama_token_to_piece(vocab, toks[i], buf.data(), (int)buf.size(), 0, false);
        if (m > 0) fwrite(buf.data(), 1, m, stdout);
    }
    printf("\"\n");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 256; cp.n_threads = nthr;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx fail\n"); return 1; }

    llama_batch b = llama_batch_get_one(toks.data(), (int)toks.size());
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode fail\n"); return 1; }
    float * lg = llama_get_logits_ith(ctx, -1);
    int nv = llama_vocab_n_tokens(vocab);

    std::vector<int> idx(nv); for (int i = 0; i < nv; i++) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](int a, int c){ return lg[a] > lg[c]; });
    printf("top5 after prompt:\n");
    for (int i = 0; i < 5; i++) {
        printf("  top%d id=%d logit=%.6f piece=\"", i + 1, idx[i], lg[idx[i]]);
        int m = llama_token_to_piece(vocab, idx[i], buf.data(), (int)buf.size(), 0, false);
        if (m > 0) fwrite(buf.data(), 1, m, stdout);
        printf("\"\n");
    }

    printf("greedy:");
    for (int g = 0; g < ngen; g++) {
        int best = 0; for (int i = 1; i < nv; i++) if (lg[i] > lg[best]) best = i;
        printf(" %d", best);
        int m = llama_token_to_piece(vocab, best, buf.data(), (int)buf.size(), 0, false);
        printf("("); if (m > 0) fwrite(buf.data(), 1, m, stdout); printf(")");
        fflush(stdout);
        if (g + 1 < ngen) {
            std::vector<llama_token> one(1, best);
            llama_batch b2 = llama_batch_get_one(one.data(), 1);
            if (llama_decode(ctx, b2) != 0) { fprintf(stderr, "decode2 fail\n"); break; }
            lg = llama_get_logits_ith(ctx, -1);
        }
    }
    printf("\n");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
