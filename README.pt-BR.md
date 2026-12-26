# welch-t-test-power-analysis

**Teste de hipótese para a diferença entre médias: teste t de Welch e análise de poder por Monte Carlo**

🇺🇸 [Read in English](README.md)

Implementação do zero do **teste t de Welch** para comparar dois grupos independentes, aplicada a um ensaio clínico simulado: um novo medicamento anti-hipertensivo reduz a pressão arterial sistólica em relação a um placebo? O script também simula diferentes cenários e faz uma **análise de poder** por Monte Carlo para responder quantos pacientes um estudo realmente precisa.

**Stack:** Python · NumPy · SciPy · pandas · Matplotlib

> **Observação:** todos os dados são **sintéticos**, gerados por simulação para fins educacionais. Nada aqui é dado clínico real.

---

## O problema

Uma clínica quer saber se um novo medicamento reduz a pressão arterial sistólica (mmHg) em relação a um placebo. Os pacientes são divididos em dois grupos independentes, e a pressão é medida após 8 semanas.

- **H0:** μ(medicamento) = μ(placebo): o medicamento não tem efeito na média
- **H1:** μ(medicamento) ≠ μ(placebo): o medicamento altera a média (teste bilateral)
- **Nível de significância:** α = 0,05

## O que o script faz

1. **Gera dados sintéticos** para os dois grupos a partir de distribuições Normais, com efeito real e desvio padrão configuráveis.
2. **Implementa o teste t de Welch manualmente**, com as fórmulas escritas na docstring: estatística t, graus de liberdade de Welch-Satterthwaite, p-valor bilateral, intervalo de confiança da diferença e d de Cohen. Depois confere o resultado com `scipy.stats.ttest_ind(equal_var=False)`.
3. **Plota** a distribuição dos grupos (histograma e boxplot) e a distribuição t com a região de rejeição.
4. **Simula cinco cenários** para mostrar como tamanho da amostra, tamanho do efeito e variabilidade mudam a conclusão.
5. **Estima o poder estatístico** por Monte Carlo (2.000 simulações por ponto) para vários tamanhos de amostra e de efeito.

## Resultados

### Cenário base (50 pacientes por grupo, efeito real = −8 mmHg, DP = 15)

| Métrica | Valor |
|---|---|
| Média (medicamento / placebo) | 139,12 / 151,37 mmHg |
| Diferença observada | −12,24 mmHg |
| Estatística t (gl) | −5,318 (98,0) |
| p-valor | 6,61 × 10⁻⁷ |
| IC 95% da diferença | [−16,81 ; −7,68] |
| d de Cohen | −1,06 |
| Decisão | Rejeita H0 |

A diferença observada (−12,24) é maior que o efeito real (−8). Isso é variabilidade amostral comum, não um erro.

![Distribuição da pressão sistólica por grupo](resultados/pt/grafico_1_distribuicao_grupos.png)

![Distribuição t sob H0 com a região de rejeição](resultados/pt/grafico_2_regiao_rejeicao.png)

### Comparação de cenários

| Cenário | n / grupo | Efeito real | DP | Dif. observada | t | p-valor | d de Cohen | Decisão |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A) Efeito moderado, amostra média | 50 | −8 | 15 | −12,24 | −5,32 | < 0,0001 | −1,06 | Rejeita H0 |
| B) Efeito moderado, amostra pequena | 10 | −8 | 15 | −9,02 | −1,69 | 0,1126 | −0,76 | Não rejeita |
| C) Sem efeito real (H0 verdadeira) | 50 | 0 | 15 | −2,53 | −0,90 | 0,3695 | −0,18 | Não rejeita |
| D) Efeito pequeno, amostra grande | 300 | −3 | 15 | −2,87 | −2,27 | 0,0236 | −0,19 | Rejeita H0 |
| E) Efeito moderado, dados muito dispersos | 50 | −8 | 30 | −16,27 | −2,76 | 0,0069 | −0,55 | Rejeita H0 |

O que cada um mostra:

- **B:** um efeito real pode passar despercebido quando a amostra é pequena.
- **C:** sem efeito real, normalmente não rejeitamos H0, mas com α = 5% cerca de 5% dos estudos rejeitariam por acaso (erro tipo I).
- **D:** um efeito minúsculo vira estatisticamente significativo com pacientes suficientes, por isso a relevância clínica precisa ser avaliada além do p-valor.
- **E:** mais variabilidade reduz o d de Cohen e o poder do teste.

### Poder estatístico (probabilidade de detectar o efeito)

| Efeito real | n=10 | n=20 | n=30 | n=50 | n=80 | n=120 | n=200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| −3 mmHg | 0,07 | 0,09 | 0,12 | 0,15 | 0,25 | 0,33 | 0,52 |
| −5 mmHg | 0,11 | 0,17 | 0,25 | 0,37 | 0,57 | 0,73 | 0,91 |
| −8 mmHg | 0,21 | 0,38 | 0,53 | 0,73 | 0,91 | 0,98 | 1,00 |

![Poder do teste x tamanho da amostra](resultados/pt/grafico_3_poder_do_teste.png)

Para atingir o poder convencional de 80% com DP = 15, o estudo precisa de **50 a 80 pacientes por grupo para um efeito de 8 mmHg** (a curva cruza 80% por volta de 60) e de **120 a 200 por grupo para um efeito de 5 mmHg**. Um efeito de 3 mmHg exigiria mais de 200 por grupo.

## Como executar

```bash
git clone https://github.com/miguel-piedade-cs/welch-t-test-power-analysis.git
cd welch-t-test-power-analysis
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Gerar só os gráficos (cenário base + análise de poder):

```bash
python welch-t-test.py graficos
```

Gerar só a tabela de cenários (CSV):

```bash
python welch-t-test.py csv
```

Sem argumentos, o script gera tudo. Os arquivos vão para `resultados/` por padrão; use `--saida <pasta>` para mudar.

Por padrão, os gráficos e a tabela de cenários são gerados nos dois idiomas, em `resultados/pt/` e `resultados/en/`. Para gerar apenas um idioma, adicione `--lang pt` ou `--lang en` (por exemplo, `python welch-t-test.py csv --lang pt`).

| Comando | Saída |
|---|---|
| `graficos` | Três gráficos PNG por idioma, em `resultados/pt/` e `resultados/en/` |
| `csv` | `resultados/pt/tabela_cenarios.csv` e `resultados/en/scenario_table.csv` |

As sementes aleatórias são fixas, então os resultados são reproduzíveis e cada comando gera os mesmos números rodando sozinho ou junto com o outro. Mude `SEMENTE` no script para ver outras amostras.

## Estrutura do projeto

```
welch-t-test-power-analysis/
├── welch-t-test.py                         # implementação do teste, simulações e CLI
├── requirements.txt
├── resultados/                             # gráficos e CSV, uma pasta por idioma (pt/, en/)
├── README.md
└── README.pt-BR.md
```

## Limitações

- Dados sintéticos com processo gerador conhecido e Normal, então as premissas do teste t valem por construção.
- Uma única amostra simulada por cenário: as diferenças observadas variam em torno do efeito real conforme a semente.
- A análise de poder assume grupos de mesmo tamanho e desvios padrão iguais na simulação.

## Sobre

Desenvolvido por **Miguel Piedade** ([@miguel-piedade-cs](https://github.com/miguel-piedade-cs)) para a disciplina de Modelagem Linear para Aprendizado de Máquina do curso de Ciência da Computação da FIAP.
