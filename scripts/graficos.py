"""graficos.py — gráficos e números dos slides de resultados, a partir dos .out
gerados por scripts/experimentos.sh

Uso (na raiz do repositório):
    python3 scripts/graficos.py logs/experimentos_*.out
Saída em results/graficos/:
    loss.png        loss de treino e validação x passos            (slide "O treino funciona")
    placar.png      tempo por passo de cada versão, por fase        (slide "Placar")
    omp.png         speedup da OpenMP x threads                     (conclusão CPU)
    mpi_forte.png   escala forte: speedup x P, com o ideal          (slide MPI)
    mpi_fraca.png   escala fraca: tempo por passo x P, ideal plano  (slide MPI)
    mpi_comm.png    t_compute x t_comm por P                        (slide MPI)
    gpu.png         t_compute x t_transfer: naive, resident, CUDA   (slide GPU)
    cuda_fases.png  fases do passo da CUDA para cada B (cópia x cálculo)
    cuda_B.png      throughput da CUDA x B
    corretude.png   curva de loss de cada versão x sequencial       (slide corretude)
    numeros.md      os [__] dos slides e a tabela do NPAD
    execucoes.csv   uma linha por execução (médias sem o passo 0)

Todas as médias por passo excluem o passo 0 (aquecimento), como nos binários.
Gráficos que dependem de dados ausentes são pulados com um aviso.
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "results" / "graficos"

# cores das fases e das versões iguais às dos slides
FASE_COR = {"t_compute": "#14213d", "t_comm": "#b5531a", "t_transfer": "#2f5d9e", "t_update": "#2e6b3a"}
FASE_NOME = {"t_compute": "cálculo", "t_comm": "comunicação", "t_transfer": "transferência", "t_update": "AdamW"}
SERIE = ["#2f5d9e", "#b5531a", "#2e6b3a", "#7a5aa6", "#c4932b"]
TEXTO, TEXTO_2, GRADE, FUNDO = "#14213d", "#4a5568", "#e4e0d5", "#fffdf8"   # cores dos slides
NOME_VERSAO = {
    "serial": "Sequencial", "omp": "OpenMP CPU", "mpi": "MPI + OpenMP",
    "omp_gpu_naive": "OpenMP GPU naive", "omp_gpu_resident": "OpenMP GPU resident", "cuda": "CUDA",
}

plt.rcParams.update({
    "figure.facecolor": FUNDO, "axes.facecolor": FUNDO, "savefig.facecolor": FUNDO,
    "axes.edgecolor": GRADE, "axes.labelcolor": TEXTO_2, "axes.titlecolor": TEXTO,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 11, "xtick.color": TEXTO_2, "ytick.color": TEXTO_2,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.grid": True, "grid.color": GRADE,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "legend.frameon": False, "axes.axisbelow": True, "legend.fontsize": 10, "font.size": 11, "lines.linewidth": 2,
})


# ---------------------------------------------------------------- leitura dos .out
def ler_out(caminhos):
    """devolve (info: dict, runs: lista de dicts com 'passos' DataFrame)"""
    info, runs = {}, []
    for caminho in caminhos:
        atual = None
        for linha in Path(caminho).read_text(errors="replace").splitlines():
            if linha.startswith("#INFO "):
                k, _, v = linha[6:].partition("=")
                modo = info.get("_modo_atual", "")
                if k == "modo":
                    info["_modo_atual"] = modo = v
                info[f"{modo}.{k}" if k != "modo" else f"{v}.modo"] = v
            elif linha.startswith("#RUN "):
                atual = dict(kv.split("=", 1) for kv in linha[5:].split() if "=" in kv)
                atual.update(arquivo=str(caminho), linhas=[], val=[], modo=info.get("_modo_atual", ""))
            elif linha.startswith("#END") and atual is not None:
                runs.append(_fechar(atual))
                atual = None
            elif atual is not None:
                _linha_run(atual, linha)
    info.pop("_modo_atual", None)
    # a mesma configuração medida mais de uma vez: fica a execução com mais passos
    melhor = {}
    for r in (r for r in runs if r is not None):
        k = (r["exp"], r["versao"], r["nos"], r["p"], r["threads"], r["B"], r["B_global"], r["T"])
        if k not in melhor or len(r["passos"]) > len(melhor[k]["passos"]):
            melhor[k] = r
    return info, list(melhor.values())


def _linha_run(r, linha):
    if re.match(r"^\d+,", linha):
        r["linhas"].append(linha.split(","))
    elif m := re.match(r"val loss inicial: ([\d.]+)", linha):
        r["val"].append((-1, float(m[1])))
    elif m := re.match(r"val step (\d+): ([\d.]+)", linha):
        r["val"].append((int(m[1]), float(m[2])))
    elif m := re.match(r"val loss final: ([\d.]+)", linha):
        r["val_final"] = float(m[1])
    elif m := re.search(r"desbalanceamento: compute máx ([\d.]+) ms, média ([\d.]+) ms \(([\d.]+)%\); "
                        r"comm mín \(pura\) ([\d.]+) ms, máx ([\d.]+) ms", linha):
        r.update(desbal_pct=float(m[3]), comm_pura_ms=float(m[4]))
    elif m := re.search(r"GPU: (.+?) \(sm_", linha):
        r["gpu"] = m[1]


def _fechar(r):
    if r.get("status", "0") != "0" or not r["linhas"]:
        print(f"aviso: execução {r.get('exp')}/{r.get('versao')} falhou ou sem dados ({r['arquivo']})")
        return None
    df = pd.DataFrame(r.pop("linhas"), columns=["step", "loss", "t_compute", "t_comm", "t_transfer", "t_update"])
    df = df.astype({"step": int, "loss": float, "t_compute": float, "t_comm": float,
                    "t_transfer": float, "t_update": float})
    r["passos"] = df
    for k in ("p", "threads", "B", "B_global", "T", "nos"):
        r[k] = int(r.get(k, 1))
    med = df[df.step > 0] if len(df) > 1 else df
    for f in FASE_COR:
        r[f + "_ms"] = 1e3 * med[f].mean()
    r["passo_ms"] = sum(r[f + "_ms"] for f in FASE_COR)
    r["tokens_s"] = r["B_global"] * r["T"] / (r["passo_ms"] / 1e3)
    r["loss_ini"], r["loss_fim"] = df.loss.iloc[0], df.loss.iloc[-1]
    return r


def tabela(runs):
    cols = ["modo", "exp", "versao", "nos", "p", "threads", "B", "B_global", "T", "t_compute_ms",
            "t_comm_ms", "t_transfer_ms", "t_update_ms", "passo_ms", "tokens_s", "loss_ini", "loss_fim",
            "desbal_pct", "comm_pura_ms", "wall_s"]
    return pd.DataFrame([{c: r.get(c) for c in cols} for r in runs])


def salvar(fig, nome):
    fig.tight_layout()
    fig.savefig(SAIDA / nome, dpi=200)
    plt.close(fig)
    print(f"gravado results/graficos/{nome}")


def eixo_pot2(ax, valores):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(valores))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))


def sel(runs, exp, versao=None):
    return [r for r in runs if r["exp"] == exp and (versao is None or r["versao"] == versao)]


# ---------------------------------------------------------------- gráficos
def g_loss(runs, num):
    cand = sel(runs, "loss")
    if not cand:
        return print("aviso: sem exp=loss, loss.png pulado")
    r = max(cand, key=lambda r: (len(r["val"]), r["versao"] != "cuda"))   # CPU se houver
    df = r["passos"]
    media = df.loss.rolling(20, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(df.step, df.loss, color=SERIE[0], alpha=0.25, linewidth=1)
    ax.plot(df.step, media, color=SERIE[0], label="treino (média de 20 passos)")
    if r["val"]:
        # val do passo N é medida depois de N+1 atualizações; a inicial fica em 0
        vx = [s + 1 if s >= 0 else 0 for s, _ in r["val"]]
        vy = [v for _, v in r["val"]]
        ax.plot(vx, vy, color=SERIE[1], marker="o", markersize=6, label="validação")
        ax.annotate(f"{vy[0]:.2f}", (vx[0], vy[0]), textcoords="offset points", xytext=(6, 6), color=TEXTO)
        ax.annotate(f"{vy[-1]:.2f}", (vx[-1], vy[-1]), textcoords="offset points", xytext=(-10, 10), color=TEXTO)
    ax.set_xlabel("passo de treino")
    ax.set_ylabel("loss (entropia cruzada)")
    ax.set_title(f"Loss de treino e validação, {NOME_VERSAO.get(r['versao'], r['versao'])}, "
                 f"B={r['B']}, T={r['T']}")
    ax.legend(loc="upper right")
    salvar(fig, "loss.png")
    num["loss"] = dict(versao=r["versao"], passos=len(df), treino_ini=df.loss.iloc[0],
                       treino_fim_media20=media.iloc[-1], val_ini=r["val"][0][1] if r["val"] else None,
                       val_fim=r.get("val_final", r["val"][-1][1] if r["val"] else None))


def g_placar(runs, num):
    base = sel(runs, "omp", "serial")
    if not base:
        return print("aviso: sem a serial de exp=omp, placar.png pulado")
    serial = base[0]
    linhas = [("Sequencial", serial)]
    omp = sel(runs, "omp", "omp")
    if omp:
        m = min(omp, key=lambda r: r["passo_ms"])
        linhas.append((f"OpenMP CPU ({m['threads']} thr)", m))
    mpi = sel(runs, "mpi_forte")
    if mpi:
        m = min(mpi, key=lambda r: r["passo_ms"])
        linhas.append((f"MPI + OpenMP ({m['p']}×{m['threads']})", m))
    for v in ("omp_gpu_naive", "omp_gpu_resident", "cuda"):
        for r in sel(runs, "gpu", v):
            linhas.append((NOME_VERSAO[v], r))
    linhas = [(n, r) for n, r in linhas if r["B_global"] == serial["B_global"] and r["T"] == serial["T"]]

    fig, ax = plt.subplots(figsize=(10, 0.75 * len(linhas) + 1.8))
    y = range(len(linhas))[::-1]
    for yi, (nome, r) in zip(y, linhas):
        esq = 0
        for f in FASE_COR:
            w = r[f + "_ms"] / 1e3
            if w > 0:
                ax.barh(yi, w, left=esq, color=FASE_COR[f], height=0.6, edgecolor=FUNDO, linewidth=1,
                        label=FASE_NOME[f])
            esq += w
        sp = serial["passo_ms"] / r["passo_ms"]
        ax.annotate(f"{r['passo_ms'] / 1e3:.2f} s  ({sp:.1f}×)" if r is not serial else f"{r['passo_ms'] / 1e3:.2f} s",
                    (esq, yi), textcoords="offset points", xytext=(6, -4), color=TEXTO)
    ax.set_yticks(list(y), [n for n, _ in linhas])
    ax.set_xlim(0, serial["passo_ms"] / 1e3 * 1.3)
    ax.set_xlabel("tempo por passo (s)")
    ax.grid(axis="y", visible=False)
    h, l = ax.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    uniq = {n: uniq[n] for n in FASE_NOME.values() if n in uniq}   # ordem das fases do slide
    ax.legend(uniq.values(), uniq.keys(), loc="center right")
    ax.set_title(f"Tempo por passo (B={serial['B_global']}, T={serial['T']}) · (N×) = speedup")
    salvar(fig, "placar.png")
    melhor_nome, melhor = min(linhas, key=lambda nr: nr[1]["passo_ms"])
    num["placar"] = {n: dict(passo_s=r["passo_ms"] / 1e3, speedup=serial["passo_ms"] / r["passo_ms"])
                     for n, r in linhas}
    num["melhor"] = (melhor_nome, serial["passo_ms"] / melhor["passo_ms"])


def g_omp(runs, num):
    omp = sorted(sel(runs, "omp", "omp"), key=lambda r: r["threads"])
    base = sel(runs, "omp", "serial")
    if not omp or not base:
        return print("aviso: sem exp=omp, omp.png pulado")
    s = base[0]["passo_ms"]
    th = [r["threads"] for r in omp]
    sp = [s / r["passo_ms"] for r in omp]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(th, th, color=TEXTO_2, linestyle="--", linewidth=1.5, label="ideal")
    ax.plot(th, sp, color=SERIE[0], marker="o", markersize=7, label="OpenMP CPU")
    ax.annotate(f"{sp[-1]:.1f}×", (th[-1], sp[-1]), textcoords="offset points", xytext=(-8, 10), color=TEXTO)
    eixo_pot2(ax, th)
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("threads")
    ax.set_ylabel("speedup sobre a sequencial")
    ax.set_title("OpenMP: speedup × threads")
    ax.legend(loc="upper left")
    salvar(fig, "omp.png")
    num["omp"] = [dict(threads=t, speedup=v, eficiencia=v / t) for t, v in zip(th, sp)]


def g_mpi(runs, num):
    forte = sorted(sel(runs, "mpi_forte"), key=lambda r: r["p"])
    fraca = sorted(sel(runs, "mpi_fraca"), key=lambda r: r["p"])
    if forte:
        p = [r["p"] for r in forte]
        sp = [forte[0]["passo_ms"] / r["passo_ms"] for r in forte]   # forte[0] é P = 1
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(p, p, color=TEXTO_2, linestyle="--", linewidth=1.5, label="ideal")
        ax.plot(p, sp, color=SERIE[1], marker="o", markersize=7, label=f"MPI ({forte[0]['threads']} thr/rank)")
        ax.annotate(f"{sp[-1]:.1f}×", (p[-1], sp[-1]), textcoords="offset points", xytext=(-8, 10), color=TEXTO)
        eixo_pot2(ax, p)
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("processos MPI (P)")
        ax.set_ylabel("speedup sobre P = 1")
        ax.set_title(f"Escala forte (B global = {forte[0]['B_global']})")
        ax.legend(loc="upper left")
        salvar(fig, "mpi_forte.png")
        efic = [s / pp for s, pp in zip(sp, p)]
        ate = max([pp for pp, e in zip(p, efic) if e >= 0.5], default=1)
        num["mpi_forte"] = [dict(p=pp, passo_s=r["passo_ms"] / 1e3, speedup=s, eficiencia=e)
                            for pp, r, s, e in zip(p, forte, sp, efic)]
        num["mpi_escala_ate"] = ate
        maior = forte[-1]
        comm = maior.get("comm_pura_ms", maior["t_comm_ms"])
        num["mpi_maior_p"] = dict(p=maior["p"], comm_pct=100 * comm / maior["passo_ms"],
                                  comm_com_espera_pct=100 * maior["t_comm_ms"] / maior["passo_ms"],
                                  desbal_pct=maior.get("desbal_pct"))

        # t_compute x t_comm por P (barras empilhadas)
        fig, ax = plt.subplots(figsize=(6, 5))
        x = range(len(forte))
        fundo = [0.0] * len(forte)
        for f in ("t_compute", "t_comm", "t_update"):
            v = [r[f + "_ms"] / 1e3 for r in forte]
            ax.bar(x, v, bottom=fundo, color=FASE_COR[f], width=0.6, edgecolor=FUNDO, linewidth=1,
                   label=FASE_NOME[f])
            fundo = [a + b for a, b in zip(fundo, v)]
        for xi, r in zip(x, forte):
            ax.annotate(f"comm {100 * r['t_comm_ms'] / r['passo_ms']:.1f}%", (xi, fundo[xi]),
                        textcoords="offset points", xytext=(0, 4), ha="center", color=TEXTO, fontsize=9)
        ax.set_xticks(list(x), [str(r["p"]) for r in forte])
        ax.set_ylim(0, max(fundo) * 1.18)
        ax.set_xlabel("processos MPI (P)")
        ax.set_ylabel("tempo por passo (s)")
        ax.set_title("Cálculo × comunicação por P")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right")
        salvar(fig, "mpi_comm.png")
    else:
        print("aviso: sem exp=mpi_forte, mpi_forte.png e mpi_comm.png pulados")

    if fraca:
        p = [r["p"] for r in fraca]
        t = [r["passo_ms"] / 1e3 for r in fraca]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.axhline(t[0], color=TEXTO_2, linestyle="--", linewidth=1.5, label="ideal (plano)")
        ax.plot(p, t, color=SERIE[1], marker="o", markersize=7, label=f"MPI ({fraca[0]['threads']} thr/rank)")
        ax.annotate(f"{t[-1]:.2f} s", (p[-1], t[-1]), textcoords="offset points", xytext=(-10, 10), color=TEXTO)
        eixo_pot2(ax, p)
        ax.set_ylim(0, max(t) * 1.25)
        ax.set_xlabel("processos MPI (P)")
        ax.set_ylabel("tempo por passo (s)")
        ax.set_title(f"Escala fraca (B por rank = {fraca[0]['B']})")
        ax.legend(loc="lower right")
        salvar(fig, "mpi_fraca.png")
        num["mpi_fraca"] = [dict(p=pp, passo_s=tt, eficiencia=t[0] / tt) for pp, tt in zip(p, t)]
    else:
        print("aviso: sem exp=mpi_fraca, mpi_fraca.png pulado")


def g_gpu(runs, num):
    linhas = [(NOME_VERSAO[v], r) for v in ("omp_gpu_naive", "omp_gpu_resident", "cuda") for r in sel(runs, "gpu", v)]
    if not linhas:
        return print("aviso: sem exp=gpu, gpu.png pulado")
    fig, ax = plt.subplots(figsize=(9, 0.8 * len(linhas) + 1.8))
    y = range(len(linhas))[::-1]
    for yi, (nome, r) in zip(y, linhas):
        esq = 0
        for f in ("t_transfer", "t_compute", "t_update"):
            w = r[f + "_ms"]
            ax.barh(yi, w, left=esq, color=FASE_COR[f], height=0.6, edgecolor=FUNDO, linewidth=1, label=FASE_NOME[f])
            esq += w
        ax.annotate(f"{r['passo_ms']:.1f} ms · cópia {100 * r['t_transfer_ms'] / r['passo_ms']:.1f}%",
                    (esq, yi), textcoords="offset points", xytext=(6, -4), color=TEXTO)
    ax.set_yticks(list(y), [n for n, _ in linhas])
    ax.set_xlabel("tempo por passo (ms)")
    ax.set_xlim(0, max(r["passo_ms"] for _, r in linhas) * 1.45)
    ax.grid(axis="y", visible=False)
    h, l = ax.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    uniq = {n: uniq[n] for n in FASE_NOME.values() if n in uniq}   # ordem das fases do slide
    ax.legend(uniq.values(), uniq.keys(), loc="lower right")
    r0 = linhas[0][1]
    ax.set_title(f"GPU: transferência × cálculo (B={r0['B_global']}, T={r0['T']})")
    salvar(fig, "gpu.png")
    num["gpu"] = {n: dict(passo_ms=r["passo_ms"], copia_pct=100 * r["t_transfer_ms"] / r["passo_ms"])
                  for n, r in linhas}
    d = dict(linhas)
    if "CUDA" in d and "OpenMP GPU resident" in d:
        num["cuda_x_resident"] = d["OpenMP GPU resident"]["passo_ms"] / d["CUDA"]["passo_ms"]


def g_cuda_b(runs, num):
    rs = sorted(sel(runs, "cuda_B"), key=lambda r: r["B"])
    if not rs:
        return print("aviso: sem exp=cuda_B, cuda_B.png pulado")
    b = [r["B"] for r in rs]
    tk = [r["tokens_s"] for r in rs]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(b, tk, color=SERIE[0], marker="o", markersize=7, label="CUDA")
    for x, v in zip(b, tk):
        ax.annotate(f"{v / 1e3:.1f}k", (x, v), textcoords="offset points", xytext=(0, 10), ha="center", color=TEXTO)
    eixo_pot2(ax, b)
    ax.set_ylim(0, max(tk) * 1.2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k"))
    ax.set_xlabel("B (tamanho do batch)")
    ax.set_ylabel("tokens por segundo")
    ax.set_title(f"Throughput da CUDA em função de B (T={rs[0]['T']})")
    salvar(fig, "cuda_B.png")


def g_cuda_fases(runs, num):
    """fases do passo da CUDA para cada B: quanto do passo é cópia CPU<->GPU"""
    rs = sorted(sel(runs, "cuda_B"), key=lambda r: r["B"])
    if not rs:
        return print("aviso: sem exp=cuda_B, cuda_fases.png pulado")
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(rs))
    fundo = [0.0] * len(rs)
    for f in ("t_compute", "t_transfer", "t_update"):
        v = [r[f + "_ms"] for r in rs]
        ax.bar(x, v, bottom=fundo, color=FASE_COR[f], width=0.6, edgecolor=FUNDO, linewidth=1, label=FASE_NOME[f])
        fundo = [a + b for a, b in zip(fundo, v)]
    for xi, r in zip(x, rs):
        ax.annotate(f"{r['passo_ms']:.1f} ms\ncópia {100 * r['t_transfer_ms'] / r['passo_ms']:.2f}%",
                    (xi, fundo[xi]), textcoords="offset points", xytext=(0, 4), ha="center", color=TEXTO)
    ax.set_xticks(list(x), [str(r["B"]) for r in rs])
    ax.set_ylim(0, max(fundo) * 1.3)
    ax.set_xlabel("B (tamanho do batch)")
    ax.set_ylabel("tempo por passo (ms)")
    ax.set_title(f"CUDA: tempo por passo por fase (T={rs[0]['T']})")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    salvar(fig, "cuda_fases.png")
    num["cuda_fases"] = [dict(B=r["B"], passo_ms=r["passo_ms"], copia_pct=100 * r["t_transfer_ms"] / r["passo_ms"]) for r in rs]


def g_corretude(runs, num):
    rs = sel(runs, "corretude")
    ref = [r for r in rs if r["versao"] == "serial"]
    if not rs:
        return print("aviso: sem exp=corretude, corretude.png pulado")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    base = ref[0]["passos"] if ref else None
    num["corretude"] = []
    for i, r in enumerate(rs):
        nome = NOME_VERSAO.get(r["versao"], r["versao"])
        if r["versao"] == "mpi":
            nome += f" ({r['p']} ranks)"
        df = r["passos"]
        estilo = dict(color=SERIE[i % len(SERIE)], marker="o", markersize=4)
        if r["versao"] == "serial":
            estilo = dict(color=TEXTO, linewidth=3, alpha=0.35)
        a1.plot(df.step, df.loss, label=nome, **estilo)
        if base is not None and r["versao"] != "serial":
            n = min(len(base), len(df))
            dif = ((df.loss.values[:n] - base.loss.values[:n]) / base.loss.values[:n]).__abs__()
            a2.plot(df.step.values[:n], [max(d, 1e-9) for d in dif], label=nome, **estilo)
            num["corretude"].append(dict(versao=nome, max_dif_rel=float(dif.max())))
    for a in (a1, a2):
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
    a1.set_xlabel("passo")
    a1.set_ylabel("loss")
    a1.set_title("Mesma curva de loss (B=4, T=64)")
    a1.legend()
    if base is not None:
        a2.set_yscale("log")
        a2.axhline(1e-3, color=TEXTO_2, linestyle="--", linewidth=1)
        a2.annotate("tolerância 1e-3", (0, 1e-3), textcoords="offset points", xytext=(4, 4), color=TEXTO_2, fontsize=9)
        a2.set_xlabel("passo")
        a2.set_ylabel("|loss − loss sequencial| / loss sequencial")
        a2.set_title("Diferença para a sequencial")
        a2.legend(fontsize=9)
    salvar(fig, "corretude.png")


# ---------------------------------------------------------------- números
def escrever_numeros(info, df, num):
    L = ["# Números para os slides", ""]
    if "loss" in num:
        n = num["loss"]
        L += ["## O treino funciona: a loss cai",
              f"- treino: {n['treino_ini']:.2f} → {n['treino_fim_media20']:.2f} (média dos últimos 20 passos), "
              f"{n['passos']} passos ({NOME_VERSAO.get(n['versao'], n['versao'])})"]
        if n["val_ini"] is not None:
            L.append(f"- validação: {n['val_ini']:.2f} → {n['val_fim']:.2f}")
        L.append("")
    L += ["## Tabela NPAD", "| item | valor |", "|---|---|"]
    for k in ("omp.no", "omp.cpu", "omp.nucleos_por_no", "omp.gcc", "mpi.no", "mpi.nos", "mpi.mpicc",
              "gpu.no", "gpu.cpu", "gpu.gpu", "gpu.nvcc", "omp.modelo", "omp.T", "omp.BP",
              "omp.perf_steps", "omp.loss_steps"):
        if k in info:
            L.append(f"| {k} | {info[k]} |")
    L.append("")
    if "melhor" in num:
        nome, sp = num["melhor"]
        L += ["## Placar", f"- **{nome} é {sp:.1f}× mais rápida que a sequencial**", "",
              "| versão | s/passo | speedup |", "|---|---|---|"]
        L += [f"| {n} | {v['passo_s']:.3f} | {v['speedup']:.1f}× |" for n, v in num["placar"].items()]
        L.append("")
    if "omp" in num:
        L += ["## OpenMP CPU", "| threads | speedup | eficiência |", "|---|---|---|"]
        L += [f"| {o['threads']} | {o['speedup']:.2f}× | {100 * o['eficiencia']:.0f}% |" for o in num["omp"]]
        L.append("")
    if "mpi_forte" in num:
        m = num["mpi_maior_p"]
        L += ["## MPI + OpenMP",
              f"- **escala até {num['mpi_escala_ate']} processos** (maior P com eficiência ≥ 50% na escala forte)",
              f"- comunicação = {m['comm_pct']:.1f}% do passo no maior P (={m['p']}), comunicação pura "
              f"(menor t_comm entre os ranks); com a espera pelo rank mais lento: {m['comm_com_espera_pct']:.1f}%"]
        if m["desbal_pct"] is not None:
            L.append(f"- desbalanceamento do cálculo no maior P: {m['desbal_pct']:.1f}% (1 − média/máximo entre ranks)")
        L += ["", "| P | s/passo | speedup | eficiência |", "|---|---|---|---|"]
        L += [f"| {o['p']} | {o['passo_s']:.3f} | {o['speedup']:.2f}× | {100 * o['eficiencia']:.0f}% |"
              for o in num["mpi_forte"]]
        L.append("")
    if "mpi_fraca" in num:
        L += ["Escala fraca:", "| P | s/passo | eficiência |", "|---|---|---|"]
        L += [f"| {o['p']} | {o['passo_s']:.3f} | {100 * o['eficiencia']:.0f}% |" for o in num["mpi_fraca"]]
        L.append("")
    if "gpu" in num:
        L += ["## GPU"]
        L += [f"- {n}: {v['passo_ms']:.1f} ms/passo, **cópia = {v['copia_pct']:.1f}% do passo**" for n, v in num["gpu"].items()]
        if "cuda_x_resident" in num:
            L.append(f"- **CUDA = {num['cuda_x_resident']:.1f}× OpenMP-GPU resident**")
        else:
            L.append("- CUDA × OpenMP-GPU resident: sem dados da OpenMP-GPU")
        L.append("")
    if num.get("corretude"):
        L += ["## Corretude: mesma curva de loss", "| versão | maior diferença relativa |", "|---|---|"]
        L += [f"| {c['versao']} | {c['max_dif_rel']:.1e} |" for c in num["corretude"]]
        L.append("")
    (SAIDA / "numeros.md").write_text("\n".join(L), encoding="utf-8")
    df.to_csv(SAIDA / "execucoes.csv", index=False)
    print("gravado results/graficos/numeros.md e execucoes.csv")


def main():
    arqs = sys.argv[1:] or sorted(str(p) for p in (RAIZ / "logs").glob("experimentos_*.out"))
    if not arqs:
        sys.exit("uso: python3 scripts/graficos.py logs/experimentos_*.out")
    SAIDA.mkdir(parents=True, exist_ok=True)
    info, runs = ler_out(arqs)
    print(f"{len(runs)} execuções lidas de {len(arqs)} arquivo(s)")
    num = {}
    for g in (g_loss, g_placar, g_omp, g_mpi, g_gpu, g_cuda_b, g_cuda_fases, g_corretude):
        g(runs, num)
    escrever_numeros(info, tabela(runs), num)


if __name__ == "__main__":
    main()
