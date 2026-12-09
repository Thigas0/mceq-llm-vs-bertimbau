"""Teste da hipótese principal: H0: muA = muB; H1: muA < muB (macro-F1, unilateral, alfa = 0,05).

Uso:  python analise.py   (depois de python obter_dados.py)

Confirmatório (planejado):
  - permutação pareada sobre Delta = F1macro(B) - F1macro(A), 10.000 permutações;
  - McNemar exato unilateral no acerto por notícia (teste alternativo);
  - IC 95% por bootstrap pareado percentil, 10.000 reamostragens;
  - sensibilidade: o mesmo com os 1.297 pares (inclui as notícias vazadas).
Exploratório (fora do plano): Delta e IC por corpus.

Cada procedimento aleatório usa um gerador novo default_rng(2026).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom
from statsmodels.stats.proportion import proportion_confint

RAIZ = Path(__file__).resolve().parent
PARES = RAIZ / "dados" / "limpos" / "pares.csv"
SAIDA = RAIZ / "resultados"
SEMENTE = 2026
N_PERM = 10_000
N_BOOT = 10_000
ALFA = 0.05
CLASSES = ("FAKE", "REAL")


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    """Macro-F1 (%) sobre FAKE e REAL; INDEFINIDO nunca acerta nenhuma classe (decisão 8)."""
    f1s = []
    for c in CLASSES:
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        den = 2 * tp + fp + fn
        f1s.append(0.0 if den == 0 else 2 * tp / den)
    return 100 * float(np.mean(f1s))


def acuracia(y, p) -> float:
    return 100 * float(np.mean(y == p))


def permutacao_pareada(y, pa, pb, n=N_PERM, semente=SEMENTE):
    """Troca A e B dentro de cada par com probabilidade 1/2; p unilateral (B > A)."""
    rng = np.random.default_rng(semente)
    obs = macro_f1(y, pb) - macro_f1(y, pa)
    cont = 0
    for _ in range(n):
        troca = rng.random(len(y)) < 0.5
        a_ = np.where(troca, pb, pa)
        b_ = np.where(troca, pa, pb)
        if macro_f1(y, b_) - macro_f1(y, a_) >= obs:
            cont += 1
    return obs, (cont + 1) / (n + 1), cont


def bootstrap_pareado(y, pa, pb, n=N_BOOT, semente=SEMENTE):
    """IC 95% percentil de F1(A), F1(B) e Delta, reamostrando notícias (pares)."""
    rng = np.random.default_rng(semente)
    m = len(y)
    fa, fb = np.empty(n), np.empty(n)
    for i in range(n):
        s = rng.integers(0, m, m)
        fa[i] = macro_f1(y[s], pa[s])
        fb[i] = macro_f1(y[s], pb[s])
    ic = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"ic_A": ic(fa), "ic_B": ic(fb), "ic_delta": ic(fb - fa)}


def mcnemar_exato(y, pa, pb):
    """Unilateral: H1 diz que B acerta mais que A entre os discordantes."""
    ca, cb = (pa == y), (pb == y)
    so_a = int(np.sum(ca & ~cb))
    so_b = int(np.sum(~ca & cb))
    p = float(binom.cdf(so_a, so_a + so_b, 0.5))
    lo, hi = proportion_confint(so_b, so_a + so_b, alpha=0.05, method="beta")
    return {"so_A_acerta": so_a, "so_B_acerta": so_b, "p": p,
            "razao": so_b / so_a, "ic_razao": [lo / (1 - lo), hi / (1 - hi)]}


def analisar(df: pd.DataFrame, rotulo: str, com_testes: bool = True) -> dict:
    y, pa, pb = (df[c].to_numpy() for c in ("rotulo", "pred_A", "pred_B"))
    r = {"recorte": rotulo, "n": int(len(df)),
         "falsas": int(np.sum(y == "FAKE")), "verdadeiras": int(np.sum(y == "REAL")),
         "F1_A": macro_f1(y, pa), "F1_B": macro_f1(y, pb),
         "acc_A": acuracia(y, pa), "acc_B": acuracia(y, pb)}
    r["delta"] = r["F1_B"] - r["F1_A"]
    r.update(bootstrap_pareado(y, pa, pb))
    if com_testes:
        _, p, cont = permutacao_pareada(y, pa, pb)
        r["perm_p"], r["perm_n_maior_igual"] = p, cont
        r["mcnemar"] = mcnemar_exato(y, pa, pb)
        r["rejeita_H0"] = bool(p < ALFA)
    return r


def figura(conf: dict, por_corpus: list[dict], caminho: Path) -> None:
    linhas = [conf] + por_corpus
    nomes = [f"{'Total' if r is conf else r['recorte']}\n(n = {r['n']:,})".replace(",", ".")
             for r in linhas]
    ypos = np.arange(len(linhas))[::-1].astype(float)
    fig, (e, d) = plt.subplots(1, 2, figsize=(10, 3.75), sharey=True, gridspec_kw={"width_ratios": [1.35, 1]})
    for r, yp in zip(linhas, ypos):
        for chave, ic, desl, mk, cor in (("F1_A", "ic_A", 0.14, "o", "white"),
                                         ("F1_B", "ic_B", -0.14, "s", "black")):
            v, (lo, hi) = r[chave], r[ic]
            e.errorbar(v, yp + desl, xerr=[[v - lo], [hi - v]], fmt=mk, mfc=cor,
                       mec="black", ecolor="black", capsize=3, ms=6)
        lo, hi = r["ic_delta"]
        d.errorbar(r["delta"], yp, xerr=[[r["delta"] - lo], [hi - r["delta"]]],
                   fmt="D", color="black", capsize=3, ms=6)
    for ax in (e, d):
        ax.set_yticks(ypos)
        ax.axhline(ypos[0] - 0.5, color="0.8", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    e.set_yticklabels(nomes)
    d.tick_params(labelleft=False)
    e.set_xlim(0, 100)
    e.set_xlabel("Macro-F1 (%)")
    d.axvline(0, ls="--", color="0.5", lw=1)
    d.set_xlabel("Diferença B − A (p.p.)")
    e.plot([], [], "o", mfc="white", mec="black", label="A: LLM zero-shot (qwen2.5:14b)")
    e.plot([], [], "s", color="black", label="B: BERTimbau ajustado")
    e.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(PARES)
    SAIDA.mkdir(exist_ok=True)

    conf = analisar(df[~df["vazada"]], "Confirmatório (1.182 pares)")
    sens = analisar(df, "Sensibilidade (todos os pares)")
    por_corpus = [analisar(g, nome, com_testes=False)
                  for nome, g in df[~df["vazada"]].groupby("corpus", sort=False)]
    ordem = {"Externo": 0, "FakeTrue.Br": 1, "MuMiN-PT": 2}
    por_corpus.sort(key=lambda r: ordem.get(r["recorte"], 9))

    tabela = pd.DataFrame([{
        "Corpus": r["recorte"], "n": r["n"], "falsas": r["falsas"], "verdadeiras": r["verdadeiras"],
        "Macro-F1 A": round(r["F1_A"], 1), "Macro-F1 B": round(r["F1_B"], 1),
        "Acurácia A": round(r["acc_A"], 1), "Acurácia B": round(r["acc_B"], 1)}
        for r in por_corpus + [dict(conf, recorte="Total")]])
    tabela.to_csv(SAIDA / "tabela1.csv", index=False)

    with open(SAIDA / "resultados.json", "w", encoding="utf-8") as f:
        json.dump({"confirmatorio": conf, "sensibilidade": sens,
                   "exploratorio_por_corpus": por_corpus}, f, ensure_ascii=False, indent=2)
    figura(conf, por_corpus, SAIDA / "figura1.png")

    print(tabela.to_string(index=False))
    for r in (conf, sens):
        m = r["mcnemar"]
        print(f"\n{r['recorte']}: F1 A = {r['F1_A']:.1f} {np.round(r['ic_A'], 1)}, "
              f"F1 B = {r['F1_B']:.1f} {np.round(r['ic_B'], 1)}, Delta = {r['delta']:.1f} p.p. "
              f"{np.round(r['ic_delta'], 1)}; permutação p = {r['perm_p']:.6f} "
              f"({r['perm_n_maior_igual']} de {N_PERM} >= observado); McNemar: só A {m['so_A_acerta']}, "
              f"só B {m['so_B_acerta']}, p = {m['p']:.2e}, razão {m['razao']:.1f} "
              f"{np.round(m['ic_razao'], 1)}; rejeita H0: {r['rejeita_H0']}")
    print("\nExploratório por corpus:")
    for r in por_corpus:
        print(f"  {r['recorte']}: Delta = {r['delta']:.1f} p.p. {np.round(r['ic_delta'], 1)}")


if __name__ == "__main__":
    main()
