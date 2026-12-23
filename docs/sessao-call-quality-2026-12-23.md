# Sessão: calibração do rastreio de reassortment — 2026-12-23

Ramo `stats/call-quality-impl`, tudo enviado. O passo 4 ficou feito, e o resultado não é o que o plano esperava: o controlo por permutação **não mede uma taxa de falsos positivos**. Mede sensibilidade. O que dele sobra de útil é a distribuição de referência para as métricas de rastreio — e essa diz que o corte `standard_95` é quase um passa-tudo.

## Estado

- [x] Tabelas de resultados regeneradas numa máquina nova e verificadas byte a byte contra `docs/results_2026-12-21/` (`stratum_floor*`, `year_window_screen*`, `reassortment_calls`): idênticas, a correção de determinismo de 2026-12-21 aguenta-se num build limpo
- [x] `data/raw/trees/` reposto (as árvores estavam planas em `data/raw/`); `md5sum -c docs/data_manifest.md5` passa nos 25 ficheiros
- [x] Corrida do painel reconstruída (`data/results/_panel_run/`): reproduz o plano §10.5 exatamente — 86.7% medidos nos mixed (81.6-90.5), 13.3% derivados de anotação, 65.8/1.3/57.8 por corte, os mesmos quatro genomas
- [x] Controlo por permutação implementado (`core/controls.py`, `--permute-segment/--permute-seed/--permute-global`), 131 testes passam
- [x] Seis corridas concluídas (NS e MP x 3 sementes, 6h47m em 4 cores); resultado e retratação escritos no plano (§3 e §10.5 passo 4)
- [x] `docs/results_2026-12-23/` com as três tabelas-resumo e a invocação
- [x] `scripts/regenerate_results.sh --permutation`, README secção 9
- [ ] Passo 5: investigar os picos 2005-2009 (H3) e 2010-2014 (todos os subtipos)
- [ ] Passo 6: sensibilidade das métricas relativas ao tamanho da vizinhança
- [ ] Correção da absorção de componentes ligadas (§10.2 passo 6), que muda a leitura do painel
- [ ] **Novo:** decidir se o corte de rastreio passa a sair da referência medida (§4 passo 2c)

## Decisões

- **Desenho do controlo (decisão do utilizador, ponto a ponto):** baralhar **dentro do estrato** (janela de colheita x subtipo HA), segmentos **NS e MP**, **3 sementes** cada, só os **7 pares** que contêm o segmento baralhado. A tabela de justificações está no plano §10.5 passo 4.
- **O rastreio não é contornado**, ao contrário do controlo self-against-self: as duas árvores comparadas são mesmo diferentes, logo as distâncias diferem e as métricas têm finalmente o que medir.
- **Despacho por par, não por etapa.** Uma estrela de pares à volta de um segmento dava uma única tarefa a cada chamada de etapa e deixava todos os workers menos um parados. As matrizes patrísticas passaram a ser calculadas uma vez para as seis corridas, não 14x por corrida.
- **As seis tabelas por assembly (~6.9 MB cada) não vão para git.** O registo delas é a etapa `--permutation` do script de regeneração.
- **Não renomeei `permutation_fpr.tsv` nem a coluna `fpr`.** O nome vem do desenho e já está na CLI, nos testes e no script; mudá-lo é decisão do utilizador. Os READMEs e o plano avisam em cada sítio que não é uma taxa de falsos positivos [?? renomear para `permutation_call_rate.tsv` / `call_rate`].

## Formulações a preservar

> Estas não são falsos positivos. Uma permutação dentro do estrato dá a um assembly a ponta NS de outra estirpe e deixa-lhe os outros seis segmentos, o que, pela definição do próprio projeto (§2), *é* a discordância que se deteta: o assembly permutado é uma quimera por construção. O pipeline reportá-lo é comportamento correto.

> Não há controlo estatístico por correr. O self-against-self deu zero em todos os limiares, a permutação constrói a condição em vez de a reter, e a conclusão do §3 fica a ser a resposta inteira: os falsos positivos que este projeto se propôs remover são definicionais, não estatísticos.

## Em aberto

- **O corte de rastreio.** `standard_95` admitiu **100.00% das observações baralhadas nas seis corridas**, contra 91.67% (NS) e 90.07% (MP) das reais — nove pontos de margem numa métrica cujos quartis estão a um fator de cinco. Um corte no p95 baralhado do `knn_overlap` (0.31-0.37) seria o primeiro corte de rastreio com referência medida por trás. É decisão do §4, não foi tomada.
- **`spearman_rho` não discrimina** (real 0.686 vs baralhado 0.544 na mediana). Vale a pena perguntar se continua a fazer parte do rastreio.
- A taxa de falsos negativos implícita (23.5% NS, 28.5% MP em suporte total, com um segmento trocado por inteiro) nunca foi objetivo de medição e não tem ainda leitura no plano.
- Pendências de 2026-12-22 que continuam de pé: hipótese da cronologia não confirmada; NS usa `NS.treefile` no pipeline e `NS.contree` em `compare_depth_measures.py` [?? confirmar se é intencional]; os 3 genomas "chamados sem segmento discordante".
- `scripts/regenerate_results.sh` avisa que "pelo menos uma tabela presente é mais antiga que o código de que depende", porque a etapa do pipeline vigia `src config` e eu mexi em `src/`. **É falso alarme**: o caminho de produção não foi tocado (o código novo só acrescenta flags e um ramo que se toma com `--permute-segment`), e as tabelas regeneradas saíram idênticas ao snapshot do commit anterior.

## Artefactos e ficheiros

- Plano: `docs/call_quality_plan.md` — §3 (retratação) e §10.5 passo 4 (resultado, tabelas, comparação com os dados reais)
- `docs/results_2026-12-23/` — `permutation_fpr.tsv`, `permutation_null_quantiles.tsv`, `permutation_diagnostics.tsv`, `commands/`, README com o headline
- `src/reassortment_detector/core/controls.py` — `assembly_strata`, `permute_assembly_tips`, `restrict_to_pair`, `run_permutation_control`, `permutation_null_quantiles`
- `tests/test_controls.py` (13 testes novos, inclui controlo positivo), `tests/test_equivalence.py` (contagem de workers neutra)
- `scripts/regenerate_results.sh --permutation`; README secção 9
- Resultados locais (fora de git): `data/results/permutation_control/`
- Anterior: `docs/sessao-call-quality-2026-12-22.md`

## Próximo passo

1. Ler o §10.5 passo 4 e decidir se o corte de rastreio passa a sair da referência baralhada, ou se o rastreio deixa de ser um filtro e se assume como passa-tudo.
2. Decidir sobre `spearman_rho` no rastreio.
3. Só depois, passos 5 e 6.

## Como retomar

"Retomamos o ramo `stats/call-quality-impl` do reassortment_detector; lê `docs/sessao-call-quality-2026-12-23.md` e o §10.5 passo 4 do `docs/call_quality_plan.md`, e vamos decidir o corte de rastreio a partir da referência baralhada."
