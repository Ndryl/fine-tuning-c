// gpt2_lora.c — adaptado de train_gpt2.c do llm.c (Andrej Karpathy, licença MIT,
// ver llmc/LICENSE). As camadas (kernels) são as originais; o que muda está
// descrito em gpt2_lora.h. Marcado com "LoRA:" ou "congelado:" onde difere.
#include "gpt2_lora.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ----------------------------------------------------------------------------
// utilitários (os do llmc/utils.h não podem ser incluídos em mais de um .c)

static FILE *fopen_or_die(const char *path, const char *mode) {
    FILE *f = fopen(path, mode);
    if (!f) {
        fprintf(stderr, "Erro: não consegui abrir '%s'\n", path);
        exit(EXIT_FAILURE);
    }
    return f;
}

static void fread_or_die(void *ptr, size_t size, size_t n, FILE *f, const char *what) {
    if (fread(ptr, size, n, f) != n) {
        fprintf(stderr, "Erro: leitura incompleta de %s\n", what);
        exit(EXIT_FAILURE);
    }
}

static void *malloc_or_die(size_t bytes) {
    void *p = malloc(bytes);
    if (!p) {
        fprintf(stderr, "Erro: malloc de %zu bytes falhou\n", bytes);
        exit(EXIT_FAILURE);
    }
    return p;
}

// ----------------------------------------------------------------------------
// camadas: forward e backward (B = batch, T = sequência, C = canais, V = vocab)

static void encoder_forward(float *out, const int *inp, const float *wte, const float *wpe,
                            int B, int T, int C) {
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            float *out_bt = out + b * T * C + t * C;
            int ix = inp[b * T + t];
            const float *wte_ix = wte + ix * C;
            const float *wpe_t = wpe + t * C;
            for (int i = 0; i < C; i++) {
                out_bt[i] = wte_ix[i] + wpe_t[i];
            }
        }
    }
}
// congelado: encoder_backward não existe (wte/wpe não treinam)

static void layernorm_forward(float *out, float *mean, float *rstd,
                              const float *inp, const float *weight, const float *bias,
                              int B, int T, int C) {
    float eps = 1e-5f;
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            const float *x = inp + b * T * C + t * C;
            float m = 0.0f;
            for (int i = 0; i < C; i++) { m += x[i]; }
            m = m / C;
            float v = 0.0f;
            for (int i = 0; i < C; i++) {
                float xshift = x[i] - m;
                v += xshift * xshift;
            }
            v = v / C;
            float s = 1.0f / sqrtf(v + eps);
            float *out_bt = out + b * T * C + t * C;
            for (int i = 0; i < C; i++) {
                float n = (s * (x[i] - m));
                out_bt[i] = n * weight[i] + bias[i];
            }
            mean[b * T + t] = m;
            rstd[b * T + t] = s;
        }
    }
}

// congelado: igual ao layernorm_backward do llm.c, sem dweight/dbias
static void layernorm_backward_input_only(float *dinp, const float *dout, const float *inp,
                                          const float *weight, const float *mean,
                                          const float *rstd, int B, int T, int C) {
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            const float *dout_bt = dout + b * T * C + t * C;
            const float *inp_bt = inp + b * T * C + t * C;
            float *dinp_bt = dinp + b * T * C + t * C;
            float mean_bt = mean[b * T + t];
            float rstd_bt = rstd[b * T + t];

            float dnorm_mean = 0.0f;
            float dnorm_norm_mean = 0.0f;
            for (int i = 0; i < C; i++) {
                float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
                float dnorm_i = weight[i] * dout_bt[i];
                dnorm_mean += dnorm_i;
                dnorm_norm_mean += dnorm_i * norm_bti;
            }
            dnorm_mean = dnorm_mean / C;
            dnorm_norm_mean = dnorm_norm_mean / C;

            for (int i = 0; i < C; i++) {
                float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
                float dnorm_i = weight[i] * dout_bt[i];
                float dval = 0.0f;
                dval += dnorm_i;
                dval -= dnorm_mean;
                dval -= norm_bti * dnorm_norm_mean;
                dval *= rstd_bt;
                dinp_bt[i] += dval;
            }
        }
    }
}

static void matmul_forward_naive(float *out, const float *inp, const float *weight,
                                 const float *bias, int B, int T, int C, int OC) {
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            int bt = b * T + t;
            for (int o = 0; o < OC; o++) {
                float val = (bias != NULL) ? bias[o] : 0.0f;
                for (int i = 0; i < C; i++) {
                    val += inp[bt * C + i] * weight[o * C + i];
                }
                out[bt * OC + o] = val;
            }
        }
    }
}

// out (B,T,OC) = inp (B,T,C) · weight (OC,C)^T + bias (OC)
static void matmul_forward(float *out, const float *inp, const float *weight,
                           const float *bias, int B, int T, int C, int OC) {
    const int LOOP_UNROLL = 8;
    if (B * T % LOOP_UNROLL != 0) {
        matmul_forward_naive(out, inp, weight, bias, B, T, C, OC);
        return;
    }
    #pragma omp parallel for
    for (int obt = 0; obt < B * T; obt += LOOP_UNROLL) {
        for (int o = 0; o < OC; o++) {
            float result[LOOP_UNROLL];
            for (int ibt = 0; ibt < LOOP_UNROLL; ibt++) {
                result[ibt] = (bias != NULL) ? bias[o] : 0.0f;
            }
            for (int i = 0; i < C; i++) {
                float w = weight[i + o * C];
                for (int ibt = 0; ibt < LOOP_UNROLL; ibt++) {
                    int bt = obt + ibt;
                    result[ibt] += inp[bt * C + i] * w;
                }
            }
            for (int ibt = 0; ibt < LOOP_UNROLL; ibt++) {
                int bt = obt + ibt;
                out[bt * OC + o] = result[ibt];
            }
        }
    }
}

// congelado: só a primeira metade do matmul_backward do llm.c (dinp += dout · W).
// A segunda metade (dweight/dbias) é o que o LoRA evita calcular.
static void matmul_backward_input_only(float *dinp, const float *dout, const float *weight,
                                       int B, int T, int C, int OC) {
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            const float *dout_bt = dout + b * T * OC + t * OC;
            float *dinp_bt = dinp + b * T * C + t * C;
            for (int o = 0; o < OC; o++) {
                const float *wrow = weight + o * C;
                float d = dout_bt[o];
                for (int i = 0; i < C; i++) {
                    dinp_bt[i] += wrow[i] * d;
                }
            }
        }
    }
}

static void attention_forward(float *out, float *preatt, float *att, const float *inp,
                              int B, int T, int C, int NH) {
    int C3 = C * 3;
    int hs = C / NH;
    float scale = 1.0 / sqrtf(hs);

    #pragma omp parallel for collapse(3)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                const float *query_t = inp + b * T * C3 + t * C3 + h * hs;
                float *preatt_bth = preatt + b * NH * T * T + h * T * T + t * T;
                float *att_bth = att + b * NH * T * T + h * T * T + t * T;

                float maxval = -10000.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    const float *key_t2 = inp + b * T * C3 + t2 * C3 + h * hs + C;
                    float val = 0.0f;
                    for (int i = 0; i < hs; i++) { val += query_t[i] * key_t2[i]; }
                    val *= scale;
                    if (val > maxval) { maxval = val; }
                    preatt_bth[t2] = val;
                }

                float expsum = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    float expv = expf(preatt_bth[t2] - maxval);
                    expsum += expv;
                    att_bth[t2] = expv;
                }
                float expsum_inv = expsum == 0.0f ? 0.0f : 1.0f / expsum;

                for (int t2 = 0; t2 < T; t2++) {
                    if (t2 <= t) { att_bth[t2] *= expsum_inv; }
                    else { att_bth[t2] = 0.0f; }
                }

                float *out_bth = out + b * T * C + t * C + h * hs;
                for (int i = 0; i < hs; i++) { out_bth[i] = 0.0f; }
                for (int t2 = 0; t2 <= t; t2++) {
                    const float *value_t2 = inp + b * T * C3 + t2 * C3 + h * hs + C * 2;
                    float att_btht2 = att_bth[t2];
                    for (int i = 0; i < hs; i++) { out_bth[i] += att_btht2 * value_t2[i]; }
                }
            }
        }
    }
}

static void attention_backward(float *dinp, float *dpreatt, float *datt, const float *dout,
                               const float *inp, const float *att, int B, int T, int C, int NH) {
    int C3 = C * 3;
    int hs = C / NH;
    float scale = 1.f / sqrtf(hs);

    // OpenMP: no llm.c o laço é (b, t, h), mas o passo t acumula em dvalue/dkey
    // de todos os t2 <= t, então paralelizar em t dá condição de corrida.
    // Com (b, h) fora e t dentro, cada iteração paralela só toca a fatia da
    // cabeça h do batch b (em dinp, datt e dpreatt): sem corrida, e a ordem
    // das somas em cada posição continua a da serial (resultado idêntico).
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            for (int t = 0; t < T; t++) {
                const float *att_bth = att + b * NH * T * T + h * T * T + t * T;
                float *datt_bth = datt + b * NH * T * T + h * T * T + t * T;
                float *dpreatt_bth = dpreatt + b * NH * T * T + h * T * T + t * T;
                float *dquery_t = dinp + b * T * C3 + t * C3 + h * hs;
                const float *query_t = inp + b * T * C3 + t * C3 + h * hs;

                const float *dout_bth = dout + b * T * C + t * C + h * hs;
                for (int t2 = 0; t2 <= t; t2++) {
                    const float *value_t2 = inp + b * T * C3 + t2 * C3 + h * hs + C * 2;
                    float *dvalue_t2 = dinp + b * T * C3 + t2 * C3 + h * hs + C * 2;
                    for (int i = 0; i < hs; i++) {
                        datt_bth[t2] += value_t2[i] * dout_bth[i];
                        dvalue_t2[i] += att_bth[t2] * dout_bth[i];
                    }
                }

                for (int t2 = 0; t2 <= t; t2++) {
                    for (int t3 = 0; t3 <= t; t3++) {
                        float indicator = t2 == t3 ? 1.0f : 0.0f;
                        float local_derivative = att_bth[t2] * (indicator - att_bth[t3]);
                        dpreatt_bth[t3] += local_derivative * datt_bth[t2];
                    }
                }

                for (int t2 = 0; t2 <= t; t2++) {
                    const float *key_t2 = inp + b * T * C3 + t2 * C3 + h * hs + C;
                    float *dkey_t2 = dinp + b * T * C3 + t2 * C3 + h * hs + C;
                    for (int i = 0; i < hs; i++) {
                        dquery_t[i] += key_t2[i] * dpreatt_bth[t2] * scale;
                        dkey_t2[i] += query_t[i] * dpreatt_bth[t2] * scale;
                    }
                }
            }
        }
    }
}

#define GELU_SCALING_FACTOR sqrtf(2.0f / M_PI)
static void gelu_forward(float *out, const float *inp, int N) {
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        float x = inp[i];
        float cube = 0.044715f * x * x * x;
        out[i] = 0.5f * x * (1.0f + tanhf(GELU_SCALING_FACTOR * (x + cube)));
    }
}

// com -ffast-math o GeLU quebra (llm.c #168); desliga finite-math só aqui
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-finite-math-only")))
#endif
static void gelu_backward(float *dinp, const float *inp, const float *dout, int N) {
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        float x = inp[i];
        float cube = 0.044715f * x * x * x;
        float tanh_arg = GELU_SCALING_FACTOR * (x + cube);
        float tanh_out = tanhf(tanh_arg);
        float coshf_out = coshf(tanh_arg);
        float sech_out = 1.0f / (coshf_out * coshf_out);
        float local_grad = 0.5f * (1.0f + tanh_out)
                         + x * 0.5f * sech_out * GELU_SCALING_FACTOR * (1.0f + 3.0f * 0.044715f * x * x);
        dinp[i] += local_grad * dout[i];
    }
}

static void residual_forward(float *out, const float *inp1, const float *inp2, int N) {
    #pragma omp parallel for
    for (int i = 0; i < N; i++) { out[i] = inp1[i] + inp2[i]; }
}

static void residual_backward(float *dinp1, float *dinp2, const float *dout, int N) {
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        dinp1[i] += dout[i];
        dinp2[i] += dout[i];
    }
}

static void softmax_forward(float *probs, const float *logits, int B, int T, int V, int Vp) {
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            const float *logits_bt = logits + b * T * Vp + t * Vp;
            float *probs_bt = probs + b * T * Vp + t * Vp;
            float maxval = -10000.0f;
            for (int i = 0; i < V; i++) {
                if (logits_bt[i] > maxval) { maxval = logits_bt[i]; }
            }
            float sum = 0.0f;
            for (int i = 0; i < V; i++) {
                probs_bt[i] = expf(logits_bt[i] - maxval);
                sum += probs_bt[i];
            }
            for (int i = 0; i < V; i++) { probs_bt[i] /= sum; }
            for (int i = V; i < Vp; i++) { probs_bt[i] = 0.0f; }
        }
    }
}

static void crossentropy_forward(float *losses, const float *probs, const int *targets,
                                 int B, int T, int Vp) {
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            const float *probs_bt = probs + b * T * Vp + t * Vp;
            int ix = targets[b * T + t];
            losses[b * T + t] = -logf(probs_bt[ix]);
        }
    }
}

static void crossentropy_softmax_backward(float *dlogits, const float *dlosses,
                                          const float *probs, const int *targets,
                                          int B, int T, int V, int Vp) {
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            float *dlogits_bt = dlogits + b * T * Vp + t * Vp;
            const float *probs_bt = probs + b * T * Vp + t * Vp;
            float dloss = dlosses[b * T + t];
            int ix = targets[b * T + t];
            for (int i = 0; i < V; i++) {
                float p = probs_bt[i];
                float indicator = i == ix ? 1.0f : 0.0f;
                dlogits_bt[i] += (p - indicator) * dloss;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// alocação

static void fill_in_parameter_sizes(size_t *param_sizes, GPT2Config config) {
    size_t Vp = config.padded_vocab_size;
    size_t C = config.channels;
    size_t maxT = config.max_seq_len;
    size_t L = config.num_layers;
    param_sizes[0] = Vp * C;            // wte
    param_sizes[1] = maxT * C;          // wpe
    param_sizes[2] = L * C;             // ln1w
    param_sizes[3] = L * C;             // ln1b
    param_sizes[4] = L * (3 * C) * C;   // qkvw
    param_sizes[5] = L * (3 * C);       // qkvb
    param_sizes[6] = L * C * C;         // attprojw
    param_sizes[7] = L * C;             // attprojb
    param_sizes[8] = L * C;             // ln2w
    param_sizes[9] = L * C;             // ln2b
    param_sizes[10] = L * (4 * C) * C;  // fcw
    param_sizes[11] = L * (4 * C);      // fcb
    param_sizes[12] = L * C * (4 * C);  // fcprojw
    param_sizes[13] = L * C;            // fcprojb
    param_sizes[14] = C;                // lnfw
    param_sizes[15] = C;                // lnfb
}

static float *malloc_and_point_parameters(ParameterTensors *params, const size_t *param_sizes) {
    size_t n = 0;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) { n += param_sizes[i]; }
    float *mem = (float *)malloc_or_die(n * sizeof(float));
    float **ptrs[] = {
        &params->wte, &params->wpe, &params->ln1w, &params->ln1b, &params->qkvw, &params->qkvb,
        &params->attprojw, &params->attprojb, &params->ln2w, &params->ln2b, &params->fcw,
        &params->fcb, &params->fcprojw, &params->fcprojb, &params->lnfw, &params->lnfb
    };
    float *it = mem;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        *(ptrs[i]) = it;
        it += param_sizes[i];
    }
    return mem;
}

static void fill_in_activation_sizes(size_t *act_sizes, GPT2Config config, size_t B, size_t T) {
    size_t C = config.channels;
    size_t NH = config.num_heads;
    size_t L = config.num_layers;
    size_t Vp = config.padded_vocab_size;
    act_sizes[0] = B * T * C;           // encoded
    act_sizes[1] = L * B * T * C;       // ln1
    act_sizes[2] = L * B * T;           // ln1_mean
    act_sizes[3] = L * B * T;           // ln1_rstd
    act_sizes[4] = L * B * T * 3 * C;   // qkv
    act_sizes[5] = L * B * T * C;       // atty
    act_sizes[6] = L * B * NH * T * T;  // preatt
    act_sizes[7] = L * B * NH * T * T;  // att
    act_sizes[8] = L * B * T * C;       // attproj
    act_sizes[9] = L * B * T * C;       // residual2
    act_sizes[10] = L * B * T * C;      // ln2
    act_sizes[11] = L * B * T;          // ln2_mean
    act_sizes[12] = L * B * T;          // ln2_rstd
    act_sizes[13] = L * B * T * 4 * C;  // fch
    act_sizes[14] = L * B * T * 4 * C;  // fch_gelu
    act_sizes[15] = L * B * T * C;      // fcproj
    act_sizes[16] = L * B * T * C;      // residual3
    act_sizes[17] = B * T * C;          // lnf
    act_sizes[18] = B * T;              // lnf_mean
    act_sizes[19] = B * T;              // lnf_rstd
    act_sizes[20] = B * T * Vp;         // logits
    act_sizes[21] = B * T * Vp;         // probs
    act_sizes[22] = B * T;              // losses
}

static float *malloc_and_point_activations(ActivationTensors *acts, const size_t *act_sizes) {
    size_t n = 0;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) { n += act_sizes[i]; }
    float *mem = (float *)malloc_or_die(n * sizeof(float));
    float **ptrs[] = {
        &acts->encoded, &acts->ln1, &acts->ln1_mean, &acts->ln1_rstd, &acts->qkv, &acts->atty,
        &acts->preatt, &acts->att, &acts->attproj, &acts->residual2, &acts->ln2, &acts->ln2_mean,
        &acts->ln2_rstd, &acts->fch, &acts->fch_gelu, &acts->fcproj, &acts->residual3, &acts->lnf,
        &acts->lnf_mean, &acts->lnf_rstd, &acts->logits, &acts->probs, &acts->losses
    };
    float *it = mem;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) {
        *(ptrs[i]) = it;
        it += act_sizes[i];
    }
    return mem;
}

// ----------------------------------------------------------------------------
// API

void gpt2_build_from_checkpoint(GPT2 *model, const char *checkpoint_path) {
    memset(model, 0, sizeof(*model));
    FILE *f = fopen_or_die(checkpoint_path, "rb");
    int header[256];
    fread_or_die(header, sizeof(int), 256, f, "header do modelo");
    if (header[0] != 20240326) { fprintf(stderr, "Erro: magic inválido em %s\n", checkpoint_path); exit(1); }
    if (header[1] != 3) {
        fprintf(stderr, "Erro: versão %d do checkpoint (esperado 3 = fp32). "
                        "Rode scripts/prepare_model.py\n", header[1]);
        exit(1);
    }
    model->config.max_seq_len = header[2];
    model->config.vocab_size = header[3];
    model->config.num_layers = header[4];
    model->config.num_heads = header[5];
    model->config.channels = header[6];
    model->config.padded_vocab_size = header[7];

    fill_in_parameter_sizes(model->param_sizes, model->config);
    model->num_parameters = 0;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) { model->num_parameters += model->param_sizes[i]; }
    model->params_memory = malloc_and_point_parameters(&model->params, model->param_sizes);
    fread_or_die(model->params_memory, sizeof(float), model->num_parameters, f, "pesos do modelo");
    fclose(f);
    model->mean_loss = -1.0f;
    model->use_lora = 1;
}

void gpt2_alloc(GPT2 *model, int B, int T, int lora_rank, float lora_alpha,
                unsigned long long seed) {
    GPT2Config c = model->config;
    if (T > c.max_seq_len) {
        fprintf(stderr, "Erro: T=%d maior que max_seq_len=%d\n", T, c.max_seq_len);
        exit(1);
    }
    model->batch_size = B;
    model->seq_len = T;
    fill_in_activation_sizes(model->act_sizes, c, B, T);
    model->num_activations = 0;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) { model->num_activations += model->act_sizes[i]; }
    model->acts_memory = malloc_and_point_activations(&model->acts, model->act_sizes);
    model->grads_acts_memory = malloc_and_point_activations(&model->grads_acts, model->act_sizes);
    memset(model->grads_acts_memory, 0, model->num_activations * sizeof(float));
    model->inputs = (int *)malloc_or_die((size_t)B * T * sizeof(int));
    model->targets = (int *)malloc_or_die((size_t)B * T * sizeof(int));
    // LoRA: um adaptador por camada na projeção qkv (C -> 3C)
    lora_init(&model->lora, c.num_layers, c.channels, 3 * c.channels, lora_rank, lora_alpha,
              B * T, seed);
}

void gpt2_forward(GPT2 *model, const int *inputs, const int *targets, int B, int T) {
    if (model->acts_memory == NULL) { fprintf(stderr, "Erro: chame gpt2_alloc antes\n"); exit(1); }
    if (B != model->batch_size || T != model->seq_len) {
        fprintf(stderr, "Erro: alocado para B=%d T=%d, recebido B=%d T=%d\n",
                model->batch_size, model->seq_len, B, T);
        exit(1);
    }
    size_t V = model->config.vocab_size;
    size_t Vp = model->config.padded_vocab_size;
    size_t L = model->config.num_layers;
    size_t NH = model->config.num_heads;
    size_t C = model->config.channels;

    for (int i = 0; i < B * T; i++) {
        assert(0 <= inputs[i] && (size_t)inputs[i] < V);
        if (targets != NULL) { assert(0 <= targets[i] && (size_t)targets[i] < V); }
    }
    memcpy(model->inputs, inputs, (size_t)B * T * sizeof(int));
    if (targets != NULL) { memcpy(model->targets, targets, (size_t)B * T * sizeof(int)); }

    ParameterTensors params = model->params;
    ActivationTensors acts = model->acts;
    float *residual;
    encoder_forward(acts.encoded, inputs, params.wte, params.wpe, B, T, C);
    for (size_t l = 0; l < L; l++) {
        residual = l == 0 ? acts.encoded : acts.residual3 + (l - 1) * B * T * C;

        float *l_ln1w = params.ln1w + l * C;
        float *l_ln1b = params.ln1b + l * C;
        float *l_qkvw = params.qkvw + l * 3 * C * C;
        float *l_qkvb = params.qkvb + l * 3 * C;
        float *l_attprojw = params.attprojw + l * C * C;
        float *l_attprojb = params.attprojb + l * C;
        float *l_ln2w = params.ln2w + l * C;
        float *l_ln2b = params.ln2b + l * C;
        float *l_fcw = params.fcw + l * 4 * C * C;
        float *l_fcb = params.fcb + l * 4 * C;
        float *l_fcprojw = params.fcprojw + l * C * 4 * C;
        float *l_fcprojb = params.fcprojb + l * C;

        float *l_ln1 = acts.ln1 + l * B * T * C;
        float *l_ln1_mean = acts.ln1_mean + l * B * T;
        float *l_ln1_rstd = acts.ln1_rstd + l * B * T;
        float *l_qkv = acts.qkv + l * B * T * 3 * C;
        float *l_atty = acts.atty + l * B * T * C;
        float *l_preatt = acts.preatt + l * B * NH * T * T;
        float *l_att = acts.att + l * B * NH * T * T;
        float *l_attproj = acts.attproj + l * B * T * C;
        float *l_residual2 = acts.residual2 + l * B * T * C;
        float *l_ln2 = acts.ln2 + l * B * T * C;
        float *l_ln2_mean = acts.ln2_mean + l * B * T;
        float *l_ln2_rstd = acts.ln2_rstd + l * B * T;
        float *l_fch = acts.fch + l * B * T * 4 * C;
        float *l_fch_gelu = acts.fch_gelu + l * B * T * 4 * C;
        float *l_fcproj = acts.fcproj + l * B * T * C;
        float *l_residual3 = acts.residual3 + l * B * T * C;

        layernorm_forward(l_ln1, l_ln1_mean, l_ln1_rstd, residual, l_ln1w, l_ln1b, B, T, C);
        matmul_forward(l_qkv, l_ln1, l_qkvw, l_qkvb, B, T, C, 3 * C);
        // LoRA: qkv += s · (ln1 · A^T) · B^T
        if (model->use_lora) { lora_forward(&model->lora.layers[l], l_qkv, l_ln1, B * T); }
        attention_forward(l_atty, l_preatt, l_att, l_qkv, B, T, C, NH);
        matmul_forward(l_attproj, l_atty, l_attprojw, l_attprojb, B, T, C, C);
        residual_forward(l_residual2, residual, l_attproj, B * T * C);
        layernorm_forward(l_ln2, l_ln2_mean, l_ln2_rstd, l_residual2, l_ln2w, l_ln2b, B, T, C);
        matmul_forward(l_fch, l_ln2, l_fcw, l_fcb, B, T, C, 4 * C);
        gelu_forward(l_fch_gelu, l_fch, B * T * 4 * C);
        matmul_forward(l_fcproj, l_fch_gelu, l_fcprojw, l_fcprojb, B, T, 4 * C, C);
        residual_forward(l_residual3, l_residual2, l_fcproj, B * T * C);
    }
    residual = acts.residual3 + (L - 1) * B * T * C;
    layernorm_forward(acts.lnf, acts.lnf_mean, acts.lnf_rstd, residual, params.lnfw, params.lnfb, B, T, C);
    matmul_forward(acts.logits, acts.lnf, params.wte, NULL, B, T, C, Vp);
    softmax_forward(acts.probs, acts.logits, B, T, V, Vp);

    if (targets != NULL) {
        crossentropy_forward(acts.losses, acts.probs, targets, B, T, Vp);
        float mean_loss = 0.0f;
        for (int i = 0; i < B * T; i++) { mean_loss += acts.losses[i]; }
        model->mean_loss = mean_loss / (B * T);
    } else {
        model->mean_loss = -1.0f;
    }
}

void gpt2_zero_grad(GPT2 *model) {
    memset(model->grads_acts_memory, 0, model->num_activations * sizeof(float));
    lora_zero_grad(&model->lora);
}

void gpt2_backward(GPT2 *model) {
    if (model->mean_loss == -1.0f) {
        fprintf(stderr, "Erro: backward precisa de um forward com targets\n");
        exit(1);
    }
    size_t B = model->batch_size;
    size_t T = model->seq_len;
    size_t V = model->config.vocab_size;
    size_t Vp = model->config.padded_vocab_size;
    size_t L = model->config.num_layers;
    size_t NH = model->config.num_heads;
    size_t C = model->config.channels;

    ParameterTensors params = model->params;
    ActivationTensors acts = model->acts;
    ActivationTensors grads_acts = model->grads_acts;

    float dloss_mean = 1.0f / (B * T);
    for (size_t i = 0; i < B * T; i++) { grads_acts.losses[i] = dloss_mean; }

    crossentropy_softmax_backward(grads_acts.logits, grads_acts.losses, acts.probs, model->targets, B, T, V, Vp);
    matmul_backward_input_only(grads_acts.lnf, grads_acts.logits, params.wte, B, T, C, Vp);
    float *residual = acts.residual3 + (L - 1) * B * T * C;
    float *dresidual = grads_acts.residual3 + (L - 1) * B * T * C;
    layernorm_backward_input_only(dresidual, grads_acts.lnf, residual, params.lnfw,
                                  acts.lnf_mean, acts.lnf_rstd, B, T, C);

    for (int l = (int)L - 1; l >= 0; l--) {
        residual = l == 0 ? acts.encoded : acts.residual3 + (l - 1) * B * T * C;
        dresidual = l == 0 ? grads_acts.encoded : grads_acts.residual3 + (l - 1) * B * T * C;

        float *l_ln1w = params.ln1w + l * C;
        float *l_qkvw = params.qkvw + l * 3 * C * C;
        float *l_attprojw = params.attprojw + l * C * C;
        float *l_ln2w = params.ln2w + l * C;
        float *l_fcw = params.fcw + l * 4 * C * C;
        float *l_fcprojw = params.fcprojw + l * C * 4 * C;

        float *l_ln1 = acts.ln1 + l * B * T * C;
        float *l_ln1_mean = acts.ln1_mean + l * B * T;
        float *l_ln1_rstd = acts.ln1_rstd + l * B * T;
        float *l_qkv = acts.qkv + l * B * T * 3 * C;
        float *l_att = acts.att + l * B * NH * T * T;
        float *l_residual2 = acts.residual2 + l * B * T * C;
        float *l_ln2_mean = acts.ln2_mean + l * B * T;
        float *l_ln2_rstd = acts.ln2_rstd + l * B * T;
        float *l_fch = acts.fch + l * B * T * 4 * C;

        float *dl_ln1 = grads_acts.ln1 + l * B * T * C;
        float *dl_qkv = grads_acts.qkv + l * B * T * 3 * C;
        float *dl_atty = grads_acts.atty + l * B * T * C;
        float *dl_preatt = grads_acts.preatt + l * B * NH * T * T;
        float *dl_att = grads_acts.att + l * B * NH * T * T;
        float *dl_attproj = grads_acts.attproj + l * B * T * C;
        float *dl_residual2 = grads_acts.residual2 + l * B * T * C;
        float *dl_ln2 = grads_acts.ln2 + l * B * T * C;
        float *dl_fch = grads_acts.fch + l * B * T * 4 * C;
        float *dl_fch_gelu = grads_acts.fch_gelu + l * B * T * 4 * C;
        float *dl_fcproj = grads_acts.fcproj + l * B * T * C;
        float *dl_residual3 = grads_acts.residual3 + l * B * T * C;

        residual_backward(dl_residual2, dl_fcproj, dl_residual3, B * T * C);
        matmul_backward_input_only(dl_fch_gelu, dl_fcproj, l_fcprojw, B, T, 4 * C, C);
        gelu_backward(dl_fch, l_fch, dl_fch_gelu, B * T * 4 * C);
        matmul_backward_input_only(dl_ln2, dl_fch, l_fcw, B, T, C, 4 * C);
        layernorm_backward_input_only(dl_residual2, dl_ln2, l_residual2, l_ln2w,
                                      l_ln2_mean, l_ln2_rstd, B, T, C);
        residual_backward(dresidual, dl_attproj, dl_residual2, B * T * C);
        matmul_backward_input_only(dl_atty, dl_attproj, l_attprojw, B, T, C, C);
        attention_backward(dl_qkv, dl_preatt, dl_att, dl_atty, l_qkv, l_att, B, T, C, NH);

        // congelado: abaixo da qkv da camada 0 não há nada treinável (wte, wpe e
        // ln1 congelados), então na camada 0 o gradiente não desce para ln1.
        if (l > 0) { matmul_backward_input_only(dl_ln1, dl_qkv, l_qkvw, B, T, C, 3 * C); }
        // LoRA: dA, dB e a contribuição em dl_ln1 (usa o h guardado no forward)
        if (model->use_lora) {
            lora_backward(&model->lora.layers[l], dl_ln1, dl_qkv, l_ln1, model->lora.dh, B * T);
        }
        if (l > 0) {
            layernorm_backward_input_only(dresidual, dl_ln1, residual, l_ln1w,
                                          l_ln1_mean, l_ln1_rstd, B, T, C);
        }
    }
}

void gpt2_free(GPT2 *model) {
    free(model->params_memory);
    free(model->acts_memory);
    free(model->grads_acts_memory);
    free(model->inputs);
    free(model->targets);
    if (model->lora.params) { lora_free(&model->lora); }
}
