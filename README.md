# LLM em zero-shot vs. BERTimbau ajustado na detecção de notícias falsas em português

Repositório do Trabalho Final de **MCEQ 12576 — Métodos de Computação Experimental e Quantitativa** (Engenharia de Software, PUC-Campinas, 2º semestre de 2026).
Autor: Thiago Volponi Cosmo (RA 24020763).

## Pergunta e hipóteses

Em notícias em português, a classificação de veracidade por um LLM em zero-shot (A = qwen2.5:14b) está associada a menor macro-F1 do que a de um BERTimbau ajustado (B)?

- H0: μA = μB
- H1: μA < μB (unilateral), α = 0,05

O desenho é pareado (cada notícia foi classificada por A e por B), com k = 2. Os dados vêm de um experimento publicado, sem sorteio de unidades.

## Origem dos dados

| Item | Valor |
|---|---|
| Fonte | Pacote de replicação de Mori et al., *Language Models and Detection Strategies for Political Disinformation in Brazil: A Comparative Applied Study*, XLI SBBD, 2026, p. 714–727, DOI [10.5753/sbbd.2026.249311](https://doi.org/10.5753/sbbd.2026.249311) |
| Repositório | <https://github.com/adrielmori/sbbd2026-249221> |
| Versão | commit `b5dd5a64017748f84dfa76cc8be9cf8024c06032` (28/03/2026) |
| Acesso | 10/11/2026 (Marco 2); reexecução completa em 08/12/2026 (mesmos números em duas execuções) |
| Licença | Não declarada no repositório de origem. **Por isso os dados não são redistribuídos aqui**: `obter_dados.py` baixa os arquivos e confere o SHA-256. |

Arquivos usados (SHA-256 completo em `obter_dados.py`):

| Arquivo | Bytes |
|---|---|
| `codes/results/results_models/zero-shot_result.csv` | 169.592.777 |
| `codes/results/results_models/fine-tune_result.csv` | 328.854 |
| `datasets/Unified_PTBR_FakeNews.parquet` | 46.001.308 |
| `datasets/politician_dataset_validation/300-noticias-v2-filtradas.csv` | 1.960.728 |

## Como reexecutar

Requer Python 3.10+ e cerca de 250 MB livres.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python obter_dados.py             # baixa, confere SHA-256 e aplica o diário de limpeza
python analise.py                 # testes, IC, Tabela 1 e Figura 1
```

Saídas:

- `dados/limpos/pares.csv` e `dados/limpos/diario_limpeza.csv`, gerados pelo script e não versionados;
- `resultados/tabela1.csv`, `resultados/resultados.json` e `resultados/figura1.png`.

Os dados brutos nunca são editados à mão.

## Diário de limpeza (fixado em 10/11/2026)

| # | Decisão | Motivo |
|---|---|---|
| 1 | Baixar só os 4 arquivos, no commit fixado, e conferir o SHA-256 | Versão rastreável, sem redistribuir |
| 2 | Recodificar B: 0 → FAKE, 1 → REAL | Codificação do notebook de treino dos autores |
| 3 | Manter só o qwen2.5:14b no nível A | Maior modelo da Tabela 3 do artigo; critério independente do desempenho |
| 4 | Excluir FakeRecogna | Rótulo invertido no conjunto unificado; erro a favor de B |
| 5 | Excluir BoatosBr | Sem predição zero-shot |
| 6 | Recorte pareado = notícias com predição de A e de B | Desenho pareado |
| 7 | Tirar da confirmatória as notícias com texto idêntico a um texto do treino de B | Vazamento a favor de B |
| 8 | INDEFINIDO conta como erro | Resposta inválida é falha da abordagem |
| 9 | Sensibilidade: repetir o teste com todos os pares | Medir o efeito da decisão 7 |
| 10 | Manter os textos repetidos | Como no estudo original |
| 11 | Não usar `raw_response`, `explanation` nem as saídas de análise dos autores | Cegamento |

A conferência linha a linha da inversão de rótulo do FakeRecogna (decisão 4) exige o arquivo original do corpus (Hugging Face `recogna-nlp/FakeRecogna`) e não é refeita por este script.

## Análise

- **Confirmatório:** permutação pareada sobre Δ = F1macro(B) − F1macro(A), 10.000 permutações, unilateral. Teste alternativo: McNemar exato no acerto por notícia. Efeito: Δ em p.p., com IC 95% por bootstrap pareado percentil (10.000 reamostragens). Semente `numpy.random.default_rng(2026)`, recriada em cada procedimento.
- **Sensibilidade (planejada):** o mesmo, incluindo as notícias vazadas.
- **Exploratório:** Δ e IC por corpus. Esta análise não estava no plano confirmatório.

## Uso de IA

Os scripts deste repositório foram escritos com apoio do Claude (Anthropic) em 08/12/2026, a partir das decisões dos Marcos 2 e 3, e executados e conferidos pelo autor. Ver a Declaração de Uso de IA no artigo.
