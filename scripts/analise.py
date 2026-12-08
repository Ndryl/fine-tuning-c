"""analise.py — tabelas e gráficos de desempenho a partir de results/*/resumo.csv

Uso (na raiz do repositório):  python scripts/analise.py
Saída em results/analise/: tabelas .csv/.md e gráficos .png

Speedup = tempo por passo da serial / tempo por passo da versão paralela, sempre
com a serial da MESMA tarefa do array (mesmo nó): os nós da amd-512 não são
idênticos (a serial variou de 7,2 a 8,5 s/passo entre nós). As médias por passo
já excluem o passo 0 (aquecimento). Cada nº de passos (100..500) é uma repetição
independente, então os gráficos mostram a média e a faixa mín–máx entre elas.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "results" / "analise"

# paleta categórica (ordem fixa) e tintas de texto/eixos
SERIE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TEXTO = "#0b0b0b"
TEXTO_2 = "#52514e"
GRADE = "#e4e3df"
FUNDO = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": FUNDO, "axes.facecolor": FUNDO, "savefig.facecolor": FUNDO,
    "axes.edgecolor": GRADE, "axes.labelcolor": TEXTO_2, "axes.titlecolor": TEXTO,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 10, "xtick.color": TEXTO_2, "ytick.color": TEXTO_2,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.grid": True, "grid.color": GRADE,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 9, "font.size": 10,
})


def eixo_threads(ax, valores):
    """eixo x em log2 com os valores reais como marcas (1, 2, 4, ...)"""
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(valores))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))


def carregar_omp():
    df = pd.read_csv(RAIZ / "results" / "omp" / "resumo.csv")
    serial = df[df.versao == "serial"].set_index("steps")
    omp = df[df.versao == "omp"].copy()
    omp["no"] = omp["no"].str.split(".").str[0]
    omp["serial_ms"] = omp["steps"].map(serial["passo_ms"])
    omp["speedup"] = omp["serial_ms"] / omp["passo_ms"]
    omp["eficiencia"] = omp["speedup"] / omp["threads"]
    # corretude: em cada tarefa a loss final tem que ser igual à da serial
    omp["loss_igual_serial"] = omp["loss_final"] == omp["steps"].map(serial["loss_final"])
    serial = serial.reset_index()
    serial["no"] = serial["no"].str.split(".").str[0]
    return serial, omp


def tabela_por_threads(omp):
    g = omp.groupby("threads")
    t = pd.DataFrame({
        "ms_passo": g.passo_ms.mean(),
        "speedup": g.speedup.mean(),
        "speedup_min": g.speedup.min(),
        "speedup_max": g.speedup.max(),
        "eficiencia": g.eficiencia.mean(),
    }).reset_index()
    return t


def grafico_speedup(t, caminho):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    th = t.threads.tolist()
    ax.plot(th, th, ls="--", lw=1.2, color=TEXTO_2, zorder=1)
    ax.annotate("ideal (linear)", xy=(64, 64), xytext=(-82, 4), textcoords="offset points",
                color=TEXTO_2, fontsize=9)
    ax.fill_between(th, t.speedup_min, t.speedup_max, color=SERIE[0], alpha=0.15, lw=0, zorder=2)
    ax.plot(th, t.speedup, color=SERIE[0], lw=2, marker="o", ms=6,
            markeredgecolor=FUNDO, markeredgewidth=1.5, zorder=3)
    imax = t.speedup.idxmax()
    ax.annotate(f"máx. {t.speedup[imax]:.1f}× com {t.threads[imax]} threads",
                xy=(t.threads[imax], t.speedup[imax]), xytext=(-40, -48),
                textcoords="offset points", color=TEXTO, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=TEXTO_2, lw=0.8))
    eixo_threads(ax, th)
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16, 32, 64, 128]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_ylim(0.8, 160)
    ax.set_xlabel("threads OpenMP")
    ax.set_ylabel("speedup sobre a serial (×)")
    ax.set_title("OpenMP: speedup por nº de threads")
    fig.text(0.01, 0.01, "Média de 5 execuções (100–500 passos); faixa = mín–máx. "
             "GPT-2 124M + LoRA, B=4, T=64, 1 nó amd-512 (128 núcleos).",
             color=TEXTO_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def grafico_eficiencia(t, caminho):
    fig, ax = plt.subplots(figsize=(7, 4.0))
    th = t.threads.tolist()
    ax.axhline(100, ls="--", lw=1.2, color=TEXTO_2, zorder=1)
    ax.plot(th, 100 * t.eficiencia, color=SERIE[0], lw=2, marker="o", ms=6,
            markeredgecolor=FUNDO, markeredgewidth=1.5, zorder=3)
    for x, y in zip(th, 100 * t.eficiencia):
        ax.annotate(f"{y:.0f}%", xy=(x, y), xytext=(0, 8), textcoords="offset points",
                    ha="center", color=TEXTO, fontsize=8)
    eixo_threads(ax, th)
    ax.set_ylim(0, 115)
    ax.set_xlabel("threads OpenMP")
    ax.set_ylabel("eficiência paralela (%)")
    ax.set_title("OpenMP: eficiência (speedup / threads)")
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def grafico_tempo_passos(serial, omp, caminho, log=True):
    """tempo total de treino (sem o passo 0) x nº de passos, para algumas configs"""
    fig, ax = plt.subplots(figsize=(7, 4.4))
    # 32 e 64 threads quase coincidem (saturação), então 4 / 16 / 64 separam melhor
    series = [("serial", serial), ("4 threads", omp[omp.threads == 4]),
              ("16 threads", omp[omp.threads == 16]), ("64 threads", omp[omp.threads == 64])]
    for (nome, d), cor in zip(series, SERIE):
        d = d.sort_values("steps")
        minutos = d.treino_s / 60
        ax.plot(d.steps, minutos, color=cor, lw=2, marker="o", ms=6,
                markeredgecolor=FUNDO, markeredgewidth=1.5, label=nome)
        ax.annotate(nome, xy=(d.steps.iloc[-1], minutos.iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=TEXTO, fontsize=9)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.set_ylim(bottom=0)
    ax.set_xticks(sorted(serial.steps))
    ax.set_xlim(right=590)
    ax.set_xlabel("passos de treino")
    ax.set_ylabel("tempo de treino (min" + (", escala log)" if log else ")"))
    ax.set_title("Tempo total de treino por nº de passos")
    ax.legend(loc="upper left")
    fig.text(0.01, 0.01, "200 e 500 passos rodaram no nó r2n00, ~16% mais rápido que os demais "
             "(daí os degraus na serial).", color=TEXTO_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def carregar_mpi():
    """linhas do MPI com speedup contra a serial curta da mesma tarefa (mesmo nó)"""
    caminho = RAIZ / "results" / "mpi" / "resumo.csv"
    if not caminho.exists():
        return None
    df = pd.read_csv(caminho)
    if "tarefa" not in df.columns or (df.versao == "mpi").sum() == 0:
        return None
    base = df[df.versao == "serial"].set_index("tarefa")
    mpi = df[df.versao == "mpi"].copy()
    mpi["serial_ms"] = mpi["tarefa"].map(base["passo_ms"])
    mpi["speedup"] = mpi["serial_ms"] / mpi["passo_ms"]
    mpi["eficiencia"] = mpi["speedup"] / mpi["nucleos"]
    mpi["comm_pct"] = 100 * mpi["comm_ms"] / mpi["passo_ms"]
    return mpi


def media_mpi(mpi):
    g = mpi.groupby(["nos", "procs", "threads", "nucleos"])
    return pd.DataFrame({
        "ms_passo": g.passo_ms.mean(), "comm_ms": g.comm_ms.mean(), "comm_pct": g.comm_pct.mean(),
        "speedup": g.speedup.mean(), "eficiencia": g.eficiencia.mean(), "n": g.size(),
    }).reset_index()


def grafico_conjunto_speedup(t_omp, m, caminho):
    """1 nó: speedup x núcleos para OpenMP puro e MPI+OpenMP com 2 e 4 processos"""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    nuc = t_omp.threads.tolist()
    ax.plot(nuc, nuc, ls="--", lw=1.2, color=TEXTO_2, zorder=1)
    ax.annotate("ideal (linear)", xy=(64, 64), xytext=(-82, 4), textcoords="offset points",
                color=TEXTO_2, fontsize=9)
    series = [("OpenMP puro", t_omp.threads, t_omp.speedup)]
    for p in (2, 4):
        d = m[(m.nos == 1) & (m.procs == p)].sort_values("nucleos")
        series.append((f"MPI {p} proc. × OpenMP", d.nucleos, d.speedup))
    for (nome, x, y), cor in zip(series, SERIE):
        ax.plot(x, y, color=cor, lw=2, marker="o", ms=6, markeredgecolor=FUNDO,
                markeredgewidth=1.5, label=nome, zorder=3)
        ax.annotate(f"{y.iloc[-1]:.1f}×", xy=(x.iloc[-1], y.iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=TEXTO, fontsize=9)
    eixo_threads(ax, nuc)
    ax.set_xlim(0.8, 220)
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16, 32, 64, 128]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_ylim(0.8, 160)
    ax.set_xlabel("núcleos usados (processos × threads)")
    ax.set_ylabel("speedup sobre a serial (×)")
    ax.set_title("OpenMP puro × MPI + OpenMP em 1 nó")
    ax.legend(loc="upper left")
    fig.text(0.01, 0.01, "Speedup contra a serial no mesmo nó. B global = 4 (escala forte): "
             "com P processos, cada um treina B/P linhas.", color=TEXTO_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def grafico_nos_cheios(t_omp, m, caminho):
    """speedup das configurações que ocupam 1 ou 2 nós inteiros (128 / 256 núcleos)"""
    linhas = []
    for th in (64, 128):
        r = t_omp[t_omp.threads == th].iloc[0]
        linhas.append((f"OpenMP {th} threads", "OpenMP (1 nó)", r.speedup))
    for _, r in m[m.nucleos >= 128].sort_values(["nos", "nucleos", "procs"]).iterrows():
        grupo = f"MPI + OpenMP ({int(r.nos)} nó{'s' if r.nos > 1 else ''})"
        linhas.append((f"{int(r.procs)} proc. × {int(r.threads)} thr ({int(r.nucleos)} núcleos)",
                       grupo, r.speedup))
    grupos = list(dict.fromkeys(g for _, g, _ in linhas))
    cores = dict(zip(grupos, SERIE))
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(linhas) + 1.3))
    y = range(len(linhas))[::-1]
    for yi, (rot, g, s) in zip(y, linhas):
        ax.barh(yi, s, height=0.7, color=cores[g], edgecolor=FUNDO, linewidth=2)
        ax.annotate(f"{s:.1f}×", xy=(s, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", color=TEXTO, fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels([rot for rot, _, _ in linhas])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(s for *_, s in linhas) * 1.15)
    ax.set_xlabel("speedup sobre a serial (×)")
    ax.set_title("Configurações com nós inteiros", loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=cores[g], label=g) for g in grupos], loc="upper right")
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def relatorio_mpi(t_omp, m, mpi, serial):
    tab = m.sort_values(["nos", "procs", "nucleos"]).copy()
    tab = pd.DataFrame({
        "nós": tab.nos, "proc.": tab.procs, "threads/proc.": tab.threads, "núcleos": tab.nucleos,
        "ms/passo": tab.ms_passo, "comunicação (ms)": tab.comm_ms, "comunicação (%)": tab.comm_pct,
        "speedup": tab.speedup, "eficiência": tab.eficiencia,
    })
    comp = []
    for nuc in t_omp.threads:
        linha = {"núcleos": nuc, "OpenMP puro": t_omp[t_omp.threads == nuc].speedup.iloc[0]}
        for p in (2, 4):
            d = m[(m.nos == 1) & (m.procs == p) & (m.nucleos == nuc)]
            linha[f"MPI {p} proc."] = d.speedup.iloc[0] if len(d) else float("nan")
        comp.append(linha)
    comp = pd.DataFrame(comp)
    passos = sorted(mpi.steps.unique())
    # o allreduce muda a ordem das somas, então a loss não precisa ser idêntica à
    # da serial (mesmos tokens, mesmo nº de passos), só muito próxima
    ref = mpi.steps.map(serial.set_index("steps").loss_final)
    dif_loss = ((mpi.loss_final - ref).abs() / ref).max()
    melhor = m.loc[m.speedup.idxmax()]
    f2 = {"núcleos": lambda v: f"{int(v)}"}
    for c in ("OpenMP puro", "MPI 2 proc.", "MPI 4 proc."):
        f2[c] = lambda v: "—" if pd.isna(v) else f"{v:.2f}"
    md = [
        "# Análise de desempenho — OpenMP × MPI + OpenMP",
        "",
        "GPT-2 124M + LoRA (rank 8), B global = 4, T=64, nós `amd-512` (128 núcleos), "
        "gcc 8.5, OpenMPI 4.1.8. Escala forte: com P processos, cada um treina B/P linhas.",
        f"Dados do MPI: {len(mpi)} execuções ({', '.join(str(p) for p in passos)} passos); "
        "speedup contra a serial do mesmo nó.",
        "",
        f"**Corretude:** maior diferença relativa entre a loss final do MPI e a da serial "
        f"(mesmo nº de passos): {dif_loss:.1e} "
        f"({'OK, só arredondamento do allreduce' if dif_loss < 1e-4 else 'INVESTIGAR'}).",
        "",
        f"**Melhor configuração:** {int(melhor.procs)} processos × {int(melhor.threads)} threads em "
        f"{int(melhor.nos)} nó(s): {melhor.ms_passo:.0f} ms/passo, speedup {melhor.speedup:.1f}×.",
        "",
        "## Speedup no mesmo nº de núcleos (1 nó)",
        "",
        markdown(comp, f2),
        "",
        "## Todas as configurações MPI",
        "",
        markdown(tab, {"nós": lambda v: f"{int(v)}", "proc.": lambda v: f"{int(v)}",
                       "threads/proc.": lambda v: f"{int(v)}", "núcleos": lambda v: f"{int(v)}",
                       "ms/passo": lambda v: f"{v:.1f}", "comunicação (ms)": lambda v: f"{v:.1f}",
                       "comunicação (%)": lambda v: f"{v:.1f}%", "speedup": lambda v: f"{v:.2f}",
                       "eficiência": lambda v: f"{100 * v:.1f}%"}),
        "",
        "Gráficos: `mpi_speedup.png`, `mpi_nos_cheios.png`.",
    ]
    (SAIDA / "mpi.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def markdown(df, fmt):
    cab = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    linhas = ["| " + " | ".join(fmt.get(c, str)(v) for c, v in r.items()) + " |"
              for _, r in df.iterrows()]
    return "\n".join([cab, sep, *linhas])


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    serial, omp = carregar_omp()
    t = tabela_por_threads(omp)

    t.to_csv(SAIDA / "omp_por_threads.csv", index=False, float_format="%.4f")
    omp.sort_values(["steps", "threads"]).to_csv(SAIDA / "omp_detalhado.csv", index=False,
                                                 float_format="%.4f")
    grafico_speedup(t, SAIDA / "omp_speedup.png")
    grafico_eficiencia(t, SAIDA / "omp_eficiencia.png")
    grafico_tempo_passos(serial, omp, SAIDA / "omp_tempo_por_passos.png")
    grafico_tempo_passos(serial, omp, SAIDA / "omp_tempo_por_passos_linear.png", log=False)

    tab = pd.DataFrame({
        "threads": t.threads,
        "ms/passo": t.ms_passo,
        "speedup": t.speedup,
        "faixa (mín–máx)": [f"{a:.2f}–{b:.2f}" for a, b in zip(t.speedup_min, t.speedup_max)],
        "eficiência": t.eficiencia,
    })
    base = pd.DataFrame({
        "passos": serial.steps, "nó": serial.no, "serial ms/passo": serial.passo_ms,
        "serial total (min)": serial.treino_s / 60,
        "melhor OpenMP (min)": [omp[omp.steps == s].treino_s.min() / 60 for s in serial.steps],
        "loss final": serial.loss_final,
    }).sort_values("passos")
    ok = omp.loss_igual_serial.all()
    md = [
        "# Análise de desempenho — OpenMP",
        "",
        "GPT-2 124M + LoRA (rank 8), B=4, T=64, 1 nó `amd-512` (128 núcleos), gcc 8.5 `-O3 -march=native`.",
        "Speedup contra a serial da mesma tarefa (mesmo nó); médias por passo sem o passo 0.",
        "",
        f"**Corretude:** loss final da OpenMP {'idêntica' if ok else 'DIFERENTE'} à da serial "
        f"em todas as {len(omp)} execuções.",
        "",
        "## Por nº de threads (média das 5 execuções)",
        "",
        markdown(tab, {"threads": lambda v: f"{int(v)}", "ms/passo": lambda v: f"{v:.1f}",
                       "speedup": lambda v: f"{v:.2f}",
                       "eficiência": lambda v: f"{100 * v:.1f}%"}),
        "",
        "## Por nº de passos",
        "",
        markdown(base, {"passos": lambda v: f"{int(v)}", "serial ms/passo": lambda v: f"{v:.1f}",
                        "serial total (min)": lambda v: f"{v:.1f}",
                        "melhor OpenMP (min)": lambda v: f"{v:.2f}",
                        "loss final": lambda v: f"{v:.4f}"}),
        "",
        "Gráficos: `omp_speedup.png`, `omp_eficiencia.png`, `omp_tempo_por_passos.png`.",
    ]
    (SAIDA / "omp.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    mpi = carregar_mpi()
    if mpi is not None:
        m = media_mpi(mpi)
        mpi.sort_values(["steps", "nos", "procs", "threads"]).to_csv(
            SAIDA / "mpi_detalhado.csv", index=False, float_format="%.4f")
        m.to_csv(SAIDA / "mpi_por_config.csv", index=False, float_format="%.4f")
        grafico_conjunto_speedup(t, m, SAIDA / "mpi_speedup.png")
        grafico_nos_cheios(t, m, SAIDA / "mpi_nos_cheios.png")
        print()
        relatorio_mpi(t, m, mpi, serial)
    else:
        print("\n(sem dados do MPI em results/mpi/resumo.csv)")
    print(f"\narquivos em {SAIDA}")


if __name__ == "__main__":
    main()
