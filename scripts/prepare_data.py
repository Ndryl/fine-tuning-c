#!/usr/bin/env python3
"""
Baixa obras de Machado de Assis (domínio público, Projeto Gutenberg),
tokeniza com o BPE do GPT-2 e grava no formato .bin do llm.c.

    python scripts/prepare_data.py              # todas as obras da lista
    python scripts/prepare_data.py --val 0.1

Saídas (em data/):
    raw/pg<ID>.txt          cache dos textos baixados
    machado_train.bin       header int32[256] {20240520, 1, n_tokens} + uint16[n_tokens]
    machado_val.bin

Divisão: de cada obra, os primeiros (1 - val) dos tokens vão para o treino e o
final para a validação, então a validação cobre todas as obras sem misturar
trechos. Obras separadas por <|endoftext|>.
Obs.: o BPE do GPT-2 foi treinado em inglês; texto em português gera mais
tokens por palavra (acentos viram tokens de byte). Não afeta o experimento.
"""
import argparse
import os
import re
import sys

import numpy as np
import requests

# id do Gutenberg -> título (todas em português, checado via gutendex.com)
OBRAS = {
    55752: "Dom Casmurro",
    54829: "Memorias Posthumas de Braz Cubas",
    55682: "Quincas Borba",
    56737: "Esau e Jacob",
    55797: "Memorial de Ayres",
    53101: "A Mao e A Luva",
    67162: "Helena",
    67780: "Yayá Garcia",
    33056: "Historias Sem Data",
    57001: "Papeis Avulsos",
    67935: "Reliquias de Casa Velha",
    61653: "Poesias Completas",
}
MAGIC_DATA, VERSION_DATA = 20240520, 1

START_RE = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
END_RE = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK", re.I)


# o site principal às vezes responde 503; os mirrors oficiais têm os mesmos arquivos
MIRRORS = [
    "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt",
    "https://gutenberg.pglaf.org/cache/epub/{id}/pg{id}.txt",
    "https://aleph.gutenberg.org/cache/epub/{id}/pg{id}.txt",
]


def baixar(gid, raw_dir):
    path = os.path.join(raw_dir, f"pg{gid}.txt")
    if not os.path.exists(path):
        erros = []
        for m in MIRRORS:
            url = m.format(id=gid)
            try:
                r = requests.get(url, timeout=120)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                erros.append(f"{url}: {e}")
        else:
            raise RuntimeError("falha ao baixar a obra %d:\n  %s" % (gid, "\n  ".join(erros)))
        with open(path, "wb") as f:
            f.write(r.content)
    with open(path, "r", encoding="utf-8-sig") as f:
        return f.read()


def limpar(texto):
    """Tira o cabeçalho e a licença do Gutenberg e normaliza quebras de linha."""
    m = START_RE.search(texto)
    if m:
        texto = texto[m.end():]
    m = END_RE.search(texto)
    if m:
        texto = texto[:m.start()]
    texto = texto.replace("\r\n", "\n")
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip() + "\n"


def escrever(path, tokens):
    tokens = np.asarray(tokens)
    assert tokens.max() < 2**16
    header = np.zeros(256, dtype=np.int32)
    header[:3] = [MAGIC_DATA, VERSION_DATA, len(tokens)]
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(tokens.astype(np.uint16).tobytes())
    print(f"escrito {path}: {len(tokens):,} tokens")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data")
    ap.add_argument("--val", type=float, default=0.1, help="fração final de cada obra para validação")
    ap.add_argument("--ids", type=int, nargs="*", help="ids do Gutenberg (padrão: todas)")
    args = ap.parse_args()

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    raw_dir = os.path.join(args.out, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    train, val = [], []
    for gid in (args.ids or OBRAS):
        texto = limpar(baixar(gid, raw_dir))
        toks = enc.encode_ordinary(texto)
        corte = int(len(toks) * (1 - args.val))
        train += [eot] + toks[:corte]
        val += [eot] + toks[corte:]
        print(f"  {gid:6d} {OBRAS.get(gid, '?'):35s} {len(texto):>9,} chars  {len(toks):>8,} tokens")

    escrever(os.path.join(args.out, "machado_train.bin"), train)
    escrever(os.path.join(args.out, "machado_val.bin"), val)
    return 0


if __name__ == "__main__":
    sys.exit(main())
