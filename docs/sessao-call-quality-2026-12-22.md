# Sessão: calibração do rastreio de reassortment — 2026-12-22

Ramo `stats/call-quality-impl`, tudo enviado (até ao commit que adiciona este ficheiro). O trabalho passou de "reconstruir as tabelas" para "o que o painel de validação diz sobre os cortes": nenhum corte de rastreio apanha os dois reassortants esperados, e o painel é um instrumento fraco para estes cortes.

## Estado

- [x] Os dois jobs desligados de 2026-12-21 terminaram (exit 0): rarefação H3 e reconstrução de regeneração
- [x] `depth_cmp_full.tsv` era não-determinístico (ordem de um `set`, semente de hash); corrigido com ordenação (`666d73e`), tabela determinística substituiu a anterior, plano atualizado (`16df515`)
- [x] Rarefação H3 lida e registada no plano §10.5 (`83fbc8e`)
- [x] Painel de validação: `make_subset.py --include`, `config/validation_panel.tsv` (232), `panel_recall.py` com intervalos de Wilson e chamadas medidas separadas das derivadas de anotação (`3d3380f`, `d51d62f`, `6bee909`)
- [x] Corrida do painel concluída (`data/results/_panel_run/`), leitura e análise registadas no plano (`3671628`, `be51b63`)
- [x] Instalação verificada num clone limpo (116 testes passam); manifesto de dados e README corrigidos
- [ ] Passo 4: controlo por permutação (desenho por decidir)
- [ ] Passo 5: investigar os picos 2005-2009 (H3) e 2010-2014 (todos os subtipos)
- [ ] Passo 6: sensibilidade das métricas relativas ao tamanho da vizinhança
- [ ] Correção da absorção de componentes ligadas (§10.2 passo 6), que muda a leitura do painel

## Decisões

- **Ordenar os assemblies que partilham uma ponta** em `compare_depth_measures.py` — a escolha do "primeiro" dependia da ordem de um `set`, logo da semente de hash (≈9% das linhas variavam). Decisão do utilizador: aplicar e substituir as tabelas.
- **`--include` acrescenta ao sorteio sem o alterar** — o subconjunto sem `--include` continua idêntico byte a byte ao commitado.
- **Painel em dois grupos separados** — 7 RefSeq (só 4 com expectativa) e 225 co-infeções "mixed". As co-infeções dão uma taxa de chamadas, nunca uma recall.
- **Passo 3 (escolher o corte por recall vs carga) fora do caminho crítico** — os únicos rótulos à mão marcam "reassortant" onde um segmento tinha genótipo `mixed`, o mesmo proxy do painel e parcialmente circular com a regra `mixed_subtype_annotation`. Decisão do utilizador (nota vinda do chat de planeamento). Não ler nem importar os rótulos de `reassortant_ranks/`, e não escrever regra de partição enquanto não houver conjunto positivo real.
- **Mantidos:** intervalos de Wilson e coluna de anotação separada; o controlo por permutação não precisa de rótulos.

## Formulações a preservar

> O painel é um instrumento fraco para estes cortes, não prova de que os cortes estão errados: dois dos quatro genomas ficam fora do que um rastreio de discordância contemporânea consegue ver, e um terceiro falha só por largura.

Já está no plano §10.5 passo 2; aqui só como referência.

## Em aberto

- Desenho do controlo por permutação: que segmentos, quantas réplicas, se se restringe aos 7 pares do segmento baralhado [?? decisão do utilizador]. Uma réplica completa custa ≈30 min com 6 workers (bootstrap ≈1 min por par); restringir aos 7 pares não foi verificado como possível na CLI.
- Hipótese da cronologia (negativos antigos ficam fundos contra genomas posteriores): **não confirmada**, não se verificaram as datas dos vizinhos.
- NS: o pipeline passa `NS.treefile`, mas `compare_depth_measures.py` lê `NS.contree` quando existe (e agora existe, desde 2026-12-21). Pipeline e profundidade podem usar árvores NS diferentes [?? confirmar se é intencional].
- Os 3 genomas "chamados sem segmento discordante" (PR8, H7N9, H1N1pdm) dependem da correção da absorção de componentes.

## Artefactos e ficheiros

- Plano: `docs/call_quality_plan.md` (§10.5 tem a leitura da rarefação H3, o painel e a análise)
- `scripts/regenerate_results.sh` — reconstrói as tabelas pesadas por ordem de dependência (`--dry-run` primeiro)
- `scripts/make_subset.py`, `scripts/make_validation_panel.py`, `scripts/panel_recall.py`, `config/validation_panel.tsv`, `tests/test_panel.py`
- `docs/data_manifest.md5` e README: NS atualizado (árvores reconstruídas em 2026-12-21)
- Anterior: `docs/sessao-call-quality-2026-12-16.md`
- Locais à máquina e **não** no git: `data/results/` (incl. `_panel_run`, `_regen_check`), `data/raw/`, `data/subsets/`

## Próximo passo

1. Na máquina nova: seguir "Replicating this repository" do README (clone, venv, `pip install -e ".[dev]"`, copiar `data/raw/members.tsv` e `data/raw/trees/`, `md5sum -c docs/data_manifest.md5`), depois `scripts/regenerate_results.sh --dry-run`.
2. Decidir o desenho do controlo por permutação (passo 4) antes de o lançar.

## Como retomar

"Retomamos o ramo `stats/call-quality-impl` do reassortment_detector; lê `docs/sessao-call-quality-2026-12-22.md` e a secção 10.5 do `docs/call_quality_plan.md`, e vamos decidir o desenho do controlo por permutação."
