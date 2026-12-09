"""Baixa os dados de Mori et al. (SBBD 2026) e aplica o diário de limpeza.

Uso:  python obter_dados.py

Saídas:
  dados/brutos/   os 4 arquivos do pacote de replicação (não versionados)
  dados/limpos/pares.csv        uma linha por notícia pareada (1.297)
  dados/limpos/diario_limpeza.csv  contagem de cada decisão

As decisões seguem o diário de limpeza fixado em 10/11/2026 (Marco 2, Seção 4).
Este script não calcula nenhuma métrica de desempenho.
"""
from __future__ import annotations

import csv
import hashlib
import sys
import urllib.request
from pathlib import Path

import pandas as pd

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

RAIZ = Path(__file__).resolve().parent
BRUTOS = RAIZ / "dados" / "brutos"
LIMPOS = RAIZ / "dados" / "limpos"

REPO = "adrielmori/sbbd2026-249221"
COMMIT = "b5dd5a64017748f84dfa76cc8be9cf8024c06032"  # b5dd5a6, 28/03/2026
URL_LFS = f"https://media.githubusercontent.com/media/{REPO}/{COMMIT}/"

# caminho no repositório -> SHA-256 (do ponteiro Git LFS no commit fixado)
ARQUIVOS = {
    "codes/results/results_models/zero-shot_result.csv":
        "93737104c0e96eb17b54bba78ff463538ce8a3c5f9c117505bf8bfceba3ac86c",
    "codes/results/results_models/fine-tune_result.csv":
        "a66b3b367b700e886f707acf3e7910b8cd3cfbdc60f4bf2281f26384e21893fd",
    "datasets/Unified_PTBR_FakeNews.parquet":
        "4004d9d0f7ae0760d57e3ccae8d43ec93fba4e8c7c67f76cadc2e5094025c624",
    "datasets/politician_dataset_validation/300-noticias-v2-filtradas.csv":
        "53c78bbf084ca3a70cb4710c8f6d9612e9f5506c348367d05230865baceb2998",
}

MODELO_A = "qwen2.5:14b"                       # decisão 3
CORPORA_PAREADOS = ["TRE300", "FAKETRUEBR", "MUMINPT"]
CORPORA_TREINO_B = ["FRECOGNA", "FAKETRUEBR", "BOATOSBR", "MUMINPT"]
NOME_CORPUS = {"TRE300": "Externo", "FAKETRUEBR": "FakeTrue.Br", "MUMINPT": "MuMiN-PT"}

diario: list[dict] = []


def registrar(n: int, decisao: str, resultado: str) -> None:
    diario.append({"decisao": n, "descricao": decisao, "resultado": resultado})
    print(f"[decisão {n:>2}] {decisao}: {resultado}")


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def baixar() -> dict[str, Path]:
    """Decisão 1: baixa só os 4 arquivos usados, no commit fixado, e confere o SHA-256."""
    BRUTOS.mkdir(parents=True, exist_ok=True)
    locais = {}
    for caminho, esperado in ARQUIVOS.items():
        destino = BRUTOS / Path(caminho).name
        if not destino.exists() or sha256(destino) != esperado:
            print(f"baixando {caminho} ...")
            urllib.request.urlretrieve(URL_LFS + caminho, destino)
        obtido = sha256(destino)
        assert obtido == esperado, f"SHA-256 diferente em {destino.name}: {obtido}"
        locais[caminho] = destino
    registrar(1, "Baixar os 4 arquivos no commit b5dd5a6 e conferir SHA-256",
              "4 arquivos conferidos")
    return locais


def ler_zero_shot(caminho: Path) -> pd.DataFrame:
    """Lê só idx, true, pred e model (decisão 11: não usa raw_response nem explanation).

    O cabeçalho tem 6 colunas, mas parte das linhas tem 7 (explicação acrescentada
    depois); por isso a leitura é feita com o módulo csv, campo a campo.
    """
    linhas = []
    with open(caminho, encoding="utf-8", newline="") as f:
        leitor = csv.reader(f)
        cab = next(leitor)
        i_idx, i_true, i_pred, i_model = (cab.index(c) for c in ("idx", "true", "pred", "model"))
        for row in leitor:
            if row and row[i_model] == MODELO_A:
                linhas.append((row[i_idx], row[i_true], row[i_pred]))
    return pd.DataFrame(linhas, columns=["idx", "true_A", "pred_A"])


def main() -> None:
    arq = baixar()

    unificado = pd.read_parquet(arq["datasets/Unified_PTBR_FakeNews.parquet"])
    b = pd.read_csv(arq["codes/results/results_models/fine-tune_result.csv"])
    a = ler_zero_shot(arq["codes/results/results_models/zero-shot_result.csv"])

    # Decisão 2: no arquivo de B, 0 = FAKE e 1 = REAL (codificação do notebook de treino)
    mapa_b = {0: "FAKE", 1: "REAL"}
    b["pred_B"] = b["pred_label_id"].map(mapa_b)
    b["true_B"] = b["true_label_id"].map(mapa_b)
    registrar(2, "Recodificar B: 0 -> FAKE, 1 -> REAL", f"{len(b)} predições de B")

    registrar(3, f"Manter só {MODELO_A} no nível A", f"{len(a)} predições de A")

    base = unificado[["idx", "dataset_id", "text_no_url", "label"]]
    b = b.merge(base, on="idx", how="left")
    assert b["dataset_id"].notna().all(), "idx de B sem correspondência no unificado"

    # Decisão 4: FakeRecogna sai (rótulo invertido no conjunto unificado, Marco 2, 3.5).
    n_fr = int((b["dataset_id"] == "FRECOGNA").sum())
    registrar(4, "Excluir FakeRecogna", f"-{n_fr}")

    # Decisão 5: BoatosBr sai (sem predição zero-shot).
    n_bo = int((b["dataset_id"] == "BOATOSBR").sum())
    n_bo_com_a = int(b.loc[b["dataset_id"] == "BOATOSBR", "idx"].isin(a["idx"]).sum())
    assert n_bo_com_a == 0, "há notícias do BoatosBr com predição de A"
    registrar(5, "Excluir BoatosBr", f"-{n_bo}")

    # Decisão 6: recorte pareado = notícias com predição de A e de B.
    pares = b[b["dataset_id"].isin(CORPORA_PAREADOS)].merge(a, on="idx", how="inner")
    assert pares["idx"].is_unique
    contagem = pares["dataset_id"].value_counts().to_dict()
    registrar(6, "Recorte pareado (predição de A e de B)",
              f"{len(pares)} pares {contagem}")

    # Consistência dos rótulos verdadeiros entre as três fontes.
    assert (pares["label"] == pares["true_B"]).all(), "rótulo de B difere do unificado"
    assert (pares["label"] == pares["true_A"]).all(), "rótulo de A difere do unificado"

    # Decisão 7: vazamento. Treino de B = 4 corpora de treino menos os idx de validação.
    idx_val_b = set(b.loc[b["split"] == "val", "idx"])
    treino_b = unificado[unificado["dataset_id"].isin(CORPORA_TREINO_B)
                         & ~unificado["idx"].isin(idx_val_b)]
    textos_treino = set(treino_b["text_no_url"])
    pares["vazada"] = pares["text_no_url"].isin(textos_treino)
    vaz = pares[pares["vazada"]]
    registrar(7, "Tirar da confirmatória as notícias com texto idêntico ao treino de B",
              f"-{len(vaz)} {vaz['dataset_id'].value_counts().to_dict()}, "
              f"{int((vaz['label'] == 'REAL').sum())} verdadeiras; "
              f"restam {int((~pares['vazada']).sum())}")

    # Decisão 8: INDEFINIDO conta como erro (tratado na análise).
    n_indef = int((pares["pred_A"] == "INDEFINIDO").sum())
    assert set(pares["pred_A"]) <= {"FAKE", "REAL", "INDEFINIDO"}
    registrar(8, "INDEFINIDO conta como erro", f"{n_indef} casos no {MODELO_A}")

    registrar(9, "Sensibilidade: repetir o teste com todos os pares", f"{len(pares)} pares")

    # Decisão 10: textos repetidos ficam (contagem só para relato).
    conf = pares[~pares["vazada"]]
    rep = conf[conf.duplicated("text_no_url", keep=False)]
    registrar(10, "Manter textos repetidos",
              f"{len(rep)} notícias em {rep['text_no_url'].nunique()} grupos")

    registrar(11, "Não usar raw_response, explanation nem saídas de análise dos autores",
              "colunas não lidas")

    # Conferência do conjunto externo com o arquivo de Gôlo et al.: só contagem.
    tre = pd.read_csv(arq["datasets/politician_dataset_validation/300-noticias-v2-filtradas.csv"])
    print(f"[conferência] 300-noticias-v2-filtradas.csv: {len(tre)} linhas; "
          f"externo no recorte: {contagem.get('TRE300', 0)}")

    LIMPOS.mkdir(parents=True, exist_ok=True)
    saida = pares.assign(corpus=pares["dataset_id"].map(NOME_CORPUS))[
        ["idx", "corpus", "label", "pred_A", "pred_B", "vazada"]
    ].rename(columns={"label": "rotulo"})
    saida.to_csv(LIMPOS / "pares.csv", index=False)
    pd.DataFrame(diario).to_csv(LIMPOS / "diario_limpeza.csv", index=False)
    print(f"\nsalvo: {LIMPOS / 'pares.csv'} ({len(saida)} linhas)")


if __name__ == "__main__":
    main()
