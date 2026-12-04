#!/usr/bin/env python3
"""
Gera os checkpoints do GPT-2 no formato do llm.c, sem PyTorch.

    python scripts/prepare_model.py                 # 124M (padrão)
    python scripts/prepare_model.py --model 355M
    python scripts/prepare_model.py --model 774M

Saídas (em models/):
    gpt2_<tam>.bin      header int32[256] {20240326, 3, maxT, V, L, NH, C, Vp}
                        + pesos fp32 na ordem do llm.c (wte com padding até Vp)
    gpt2_tokenizer.bin  header int32[256] {20240328, 2, n_tokens, eot}
                        + para cada token: uint8 tamanho + bytes

Os pesos vêm do model.safetensors do Hugging Face, lido direto com numpy
(memmap: o 774M não precisa caber inteiro na RAM). As camadas Conv1D do HF
guardam W como [in, out]; o llm.c usa [out, in], então são transpostas.
Dependências: numpy, requests, tiktoken.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np
import requests

HF_REPO = {
    "124M": "openai-community/gpt2",
    "355M": "openai-community/gpt2-medium",
    "774M": "openai-community/gpt2-large",
}
MAGIC_MODEL, VERSION_FP32 = 20240326, 3
MAGIC_TOK, VERSION_TOK = 20240328, 2


def download(url, path):
    if os.path.exists(path):
        print(f"já existe: {path}")
        return
    tmp = path + ".part"
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {path}: {done / 2**20:.0f}/{total / 2**20:.0f} MB", end="", flush=True)
    print()
    os.replace(tmp, path)


def load_safetensors(path):
    """Lê um .safetensors sem a biblioteca: 8 bytes (tamanho do JSON) + JSON + dados."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n))
    base = 8 + n
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    tensors = {}
    for name, info in meta.items():
        if name == "__metadata__":
            continue
        assert info["dtype"] == "F32", f"{name}: dtype {info['dtype']} não suportado"
        a, b = info["data_offsets"]
        arr = raw[base + a: base + b].view(np.float32).reshape(info["shape"])
        tensors[name.removeprefix("transformer.")] = arr
    return tensors


def write_model(tensors, cfg, out_path):
    L, C, maxT, V = cfg["n_layer"], cfg["n_embd"], cfg["n_positions"], cfg["vocab_size"]
    NH = cfg["n_head"]
    Vp = ((V + 127) // 128) * 128  # 50257 -> 50304, igual ao llm.c

    header = np.zeros(256, dtype=np.int32)
    header[:8] = [MAGIC_MODEL, VERSION_FP32, maxT, V, L, NH, C, Vp]

    def t(name):
        return np.asarray(tensors[name], dtype=np.float32)

    def per_layer(fmt, transpose=False):
        for l in range(L):
            a = t(fmt.format(l))
            yield np.ascontiguousarray(a.T if transpose else a)

    n_written = 0
    with open(out_path, "wb") as f:
        f.write(header.tobytes())

        def w(arr):
            nonlocal n_written
            f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
            n_written += arr.size

        wte = t("wte.weight")
        assert wte.shape == (V, C)
        w(wte)
        w(np.zeros((Vp - V, C), dtype=np.float32))     # padding do vocabulário
        w(t("wpe.weight"))
        # ordem exata de ParameterTensors no train_gpt2.c
        for fmt, tr in [
            ("h.{}.ln_1.weight", False), ("h.{}.ln_1.bias", False),
            ("h.{}.attn.c_attn.weight", True), ("h.{}.attn.c_attn.bias", False),
            ("h.{}.attn.c_proj.weight", True), ("h.{}.attn.c_proj.bias", False),
            ("h.{}.ln_2.weight", False), ("h.{}.ln_2.bias", False),
            ("h.{}.mlp.c_fc.weight", True), ("h.{}.mlp.c_fc.bias", False),
            ("h.{}.mlp.c_proj.weight", True), ("h.{}.mlp.c_proj.bias", False),
        ]:
            for a in per_layer(fmt, tr):
                w(a)
        w(t("ln_f.weight"))
        w(t("ln_f.bias"))

    expected = (Vp * C + maxT * C + L * (C * 2 + 3 * C * C + 3 * C + C * C + C + 2 * C
                + 4 * C * C + 4 * C + 4 * C * C + C) + 2 * C)
    assert n_written == expected, (n_written, expected)
    print(f"escrito {out_path}: L={L} NH={NH} C={C} maxT={maxT} V={V} Vp={Vp}, "
          f"{n_written:,} parâmetros ({os.path.getsize(out_path) / 2**20:.0f} MB)")


def write_tokenizer(out_path):
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    n = enc.max_token_value + 1
    header = np.zeros(256, dtype=np.int32)
    header[:4] = [MAGIC_TOK, VERSION_TOK, n, enc.eot_token]
    with open(out_path, "wb") as f:
        f.write(header.tobytes())
        for i in range(n):
            b = enc.decode_bytes([i])
            assert 0 < len(b) < 256
            f.write(struct.pack("<B", len(b)))
            f.write(b)
    print(f"escrito {out_path}: {n} tokens, eot={enc.eot_token}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=HF_REPO, default="124M")
    ap.add_argument("--out", default="models")
    ap.add_argument("--keep", action="store_true", help="manter o .safetensors baixado")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    repo = HF_REPO[args.model]
    base = f"https://huggingface.co/{repo}/resolve/main"
    st_path = os.path.join(args.out, f"hf_gpt2_{args.model}.safetensors")
    download(f"{base}/model.safetensors", st_path)
    cfg = requests.get(f"{base}/config.json", timeout=60).json()

    write_model(load_safetensors(st_path), cfg, os.path.join(args.out, f"gpt2_{args.model}.bin"))
    tok_path = os.path.join(args.out, "gpt2_tokenizer.bin")
    if not os.path.exists(tok_path):
        write_tokenizer(tok_path)
    if not args.keep:
        os.remove(st_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
