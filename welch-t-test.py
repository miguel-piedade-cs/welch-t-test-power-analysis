"""
Checkpoint 5 - Modelagem Linear para Aprendizado de Máquina (FIAP)
Tema: Inferência Clássica - Teste de Hipótese para a Diferença entre Médias
Contexto: Saúde - Efeito de um novo medicamento anti-hipertensivo na pressão arterial

Situação-problema:
    Uma clínica quer saber se um novo medicamento reduz a pressão arterial sistólica
    (mmHg) em relação a um placebo. Pacientes foram divididos em dois grupos
    independentes (medicamento x placebo) e a pressão foi medida após 8 semanas.

    H0: mu_medicamento = mu_placebo   (o medicamento não tem efeito na média)
    H1: mu_medicamento != mu_placebo  (o medicamento altera a média - teste bilateral)

Os dados são SINTÉTICOS (gerados por simulação), apenas para fins acadêmicos.

Bibliotecas necessárias:  pip install -r requirements.txt

Uso:
    python welch-t-test.py graficos   # gera só os gráficos (.png)
    python welch-t-test.py csv        # gera só a tabela de cenários (.csv)
    python welch-t-test.py            # gera tudo
    (opcional: --saida PASTA  -> padrão: resultados/)
    (opcional: --lang pt|en|both -> padrão: ambos os idiomas)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # salva as imagens em arquivo (funciona sem interface gráfica)
import matplotlib.pyplot as plt
from scipy import stats

SEMENTE = 42
ALPHA = 0.05  # nível de significância padrão
rng = np.random.default_rng(SEMENTE)
PASTA_SAIDA = Path("resultados")  # definida em main() pelo argumento --saida

TEXTOS = {
    "pt": {
        "medicamento": "Medicamento",
        "distribuicao_pressao": "Distribuição da pressão sistólica",
        "pressao": "Pressão sistólica (mmHg)",
        "pacientes": "Nº de pacientes",
        "boxplot": "Boxplot por grupo",
        "rejeicao": "Região de rejeição (alpha={alpha})",
        "t_observado": "t observado = {t:.2f}",
        "distribuicao_t": "Distribuição t de Student sob H0 (gl = {gl:.1f})",
        "estatistica_t": "Estatística t",
        "densidade": "Densidade",
        "efeito": "Efeito = {ef:.0f} mmHg",
        "poder_desejado": "Poder desejado (80%)",
        "titulo_poder": "Poder do teste x tamanho da amostra por grupo (dp = 15)",
        "tamanho_amostra": "Pacientes por grupo",
        "poder": "Poder (prob. de detectar o efeito)",
    },
    "en": {
        "medicamento": "Medication",
        "distribuicao_pressao": "Distribution of systolic blood pressure",
        "pressao": "Systolic blood pressure (mmHg)",
        "pacientes": "Number of patients",
        "boxplot": "Boxplot by group",
        "rejeicao": "Rejection region (alpha={alpha})",
        "t_observado": "Observed t = {t:.2f}",
        "distribuicao_t": "Student's t distribution under H0 (df = {gl:.1f})",
        "estatistica_t": "t statistic",
        "densidade": "Density",
        "efeito": "Effect = {ef:.0f} mmHg",
        "poder_desejado": "Target power (80%)",
        "titulo_poder": "Statistical power vs. sample size per group (SD = 15)",
        "tamanho_amostra": "Patients per group",
        "poder": "Power (prob. of detecting the effect)",
    },
}

# Textos da tabela de cenários (CSV) em cada idioma
ARQUIVO_CSV = {"pt": "tabela_cenarios.csv", "en": "scenario_table.csv"}

TEXTOS_CSV = {
    "pt": {
        "colunas": ["Cenário", "n/grupo", "Efeito real", "DP", "Dif. observada",
                    "t", "p-valor", "d Cohen", "Decisão"],
        "cenarios": [
            "A) Efeito moderado, amostra média",
            "B) Efeito moderado, amostra pequena",
            "C) Sem efeito real (H0 verdadeira)",
            "D) Efeito pequeno, amostra grande",
            "E) Efeito moderado, dados muito dispersos",
        ],
        "rejeita": "Rejeita H0",
        "nao_rejeita": "Não rejeita H0",
    },
    "en": {
        "colunas": ["Scenario", "n/group", "True effect", "SD", "Observed diff.",
                    "t", "p-value", "Cohen's d", "Decision"],
        "cenarios": [
            "A) Moderate effect, medium sample",
            "B) Moderate effect, small sample",
            "C) No real effect (H0 true)",
            "D) Small effect, large sample",
            "E) Moderate effect, noisy data",
        ],
        "rejeita": "Reject H0",
        "nao_rejeita": "Fail to reject H0",
    },
}


# ---------------------------------------------------------------------------
# 1) GERAÇÃO DOS DADOS SINTÉTICOS
# ---------------------------------------------------------------------------
def gerar_dados(n_med, n_plac, media_plac=150.0, efeito=-8.0, desvio=15.0, rng=rng):
    """
    Gera pressão sistólica (mmHg) para dois grupos independentes.

    media_plac : média do grupo placebo
    efeito     : diferença real (medicamento - placebo). Negativo = reduz a pressão
    desvio     : desvio padrão populacional (igual nos dois grupos)
    """
    placebo = rng.normal(loc=media_plac, scale=desvio, size=n_plac)
    medicamento = rng.normal(loc=media_plac + efeito, scale=desvio, size=n_med)
    return medicamento, placebo


# ---------------------------------------------------------------------------
# 2) TESTE t DE WELCH - IMPLEMENTAÇÃO MANUAL (mostra as fórmulas)
# ---------------------------------------------------------------------------
def teste_welch_manual(a, b, alpha=ALPHA):
    """
    Estatística de teste (Welch, não assume variâncias iguais):

        t = (x̄1 - x̄2) / sqrt( s1²/n1 + s2²/n2 )

    Graus de liberdade (Welch-Satterthwaite):

        gl = (s1²/n1 + s2²/n2)² / [ (s1²/n1)²/(n1-1) + (s2²/n2)²/(n2-1) ]

    p-valor (bilateral) = 2 * P(T > |t|)

    Intervalo de confiança (1-alpha) para (mu1 - mu2):

        (x̄1 - x̄2) ± t_crit * sqrt( s1²/n1 + s2²/n2 )
    """
    n1, n2 = len(a), len(b)
    m1, m2 = a.mean(), b.mean()
    s1, s2 = a.std(ddof=1), b.std(ddof=1)  # desvio padrão amostral (n-1)

    erro_padrao = np.sqrt(s1**2 / n1 + s2**2 / n2)
    t = (m1 - m2) / erro_padrao

    gl = (s1**2 / n1 + s2**2 / n2) ** 2 / (
        (s1**2 / n1) ** 2 / (n1 - 1) + (s2**2 / n2) ** 2 / (n2 - 1)
    )

    p_valor = 2 * stats.t.sf(abs(t), gl)
    t_crit = stats.t.ppf(1 - alpha / 2, gl)
    ic = ((m1 - m2) - t_crit * erro_padrao, (m1 - m2) + t_crit * erro_padrao)

    # Tamanho de efeito: d de Cohen (usando desvio padrão combinado)
    sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    d_cohen = (m1 - m2) / sp

    return {
        "n_med": n1, "n_plac": n2,
        "media_med": m1, "media_plac": m2,
        "dif": m1 - m2, "t": t, "gl": gl, "p": p_valor,
        "t_crit": t_crit, "ic_inf": ic[0], "ic_sup": ic[1],
        "d_cohen": d_cohen, "rejeita_h0": p_valor < alpha,
    }


def verificar_com_scipy(a, b):
    """Confere o resultado manual com a função pronta do SciPy."""
    t, p = stats.ttest_ind(a, b, equal_var=False)  # equal_var=False -> Welch
    return t, p


def imprimir_resultado(nome, r, alpha=ALPHA):
    print(f"\n--- {nome} ---")
    print(f"n (medicamento / placebo)  : {r['n_med']} / {r['n_plac']}")
    print(f"Média medicamento          : {r['media_med']:.2f} mmHg")
    print(f"Média placebo              : {r['media_plac']:.2f} mmHg")
    print(f"Diferença de médias        : {r['dif']:.2f} mmHg")
    print(f"Estatística t              : {r['t']:.3f}  (gl = {r['gl']:.1f})")
    print(f"t crítico (±)              : {r['t_crit']:.3f}")
    print(f"p-valor                    : {r['p']:.2e}" if r['p'] < 1e-4 else f"p-valor                    : {r['p']:.4f}")
    print(f"IC {100*(1-alpha):.0f}% da diferença       : [{r['ic_inf']:.2f} ; {r['ic_sup']:.2f}]")
    print(f"d de Cohen                 : {r['d_cohen']:.2f}")
    decisao = "REJEITA H0" if r["rejeita_h0"] else "NÃO rejeita H0"
    print(f"Decisão (alpha={alpha})      : {decisao}")


# ---------------------------------------------------------------------------
# 3) CENÁRIO BASE + GRÁFICOS
# ---------------------------------------------------------------------------
def cenario_base(idiomas=("pt", "en")):
    print("=" * 70)
    print("CENÁRIO BASE: 50 pacientes por grupo, efeito real = -8 mmHg, dp = 15")
    print("=" * 70)

    med, plac = gerar_dados(n_med=50, n_plac=50, efeito=-8.0, desvio=15.0)
    r = teste_welch_manual(med, plac)
    imprimir_resultado("Resultado (implementação manual)", r)

    t_sp, p_sp = verificar_com_scipy(med, plac)
    print(f"\nConferência SciPy -> t = {t_sp:.3f} | p = {p_sp:.2e}")
    print("(devem ser iguais aos valores calculados manualmente)")

    for idioma in idiomas:
        plotar_cenario_base(med, plac, r, idioma)
    return r


def plotar_cenario_base(med, plac, r, idioma):
    textos = TEXTOS[idioma]
    pasta = PASTA_SAIDA / idioma
    pasta.mkdir(parents=True, exist_ok=True)

    # Gráfico 1: distribuição dos dois grupos
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.5))
    eixos[0].hist(plac, bins=12, alpha=0.6, label="Placebo", color="#d9534f")
    eixos[0].hist(med, bins=12, alpha=0.6, label=textos["medicamento"], color="#337ab7")
    eixos[0].axvline(plac.mean(), color="#d9534f", ls="--")
    eixos[0].axvline(med.mean(), color="#337ab7", ls="--")
    eixos[0].set_title(textos["distribuicao_pressao"])
    eixos[0].set_xlabel(textos["pressao"])
    eixos[0].set_ylabel(textos["pacientes"])
    eixos[0].legend()

    eixos[1].boxplot([plac, med])
    eixos[1].set_xticks([1, 2], ["Placebo", textos["medicamento"]])
    eixos[1].set_title(textos["boxplot"])
    eixos[1].set_ylabel(textos["pressao"])
    plt.tight_layout()
    plt.savefig(pasta / "grafico_1_distribuicao_grupos.png", dpi=150)
    plt.close()

    # Gráfico 2: distribuição t com região de rejeição
    gl, t_obs, t_crit = r["gl"], r["t"], r["t_crit"]
    limite = max(5.0, abs(t_obs) + 1.0)  # garante que o t observado apareça no gráfico
    x = np.linspace(-limite, limite, 500)
    y = stats.t.pdf(x, gl)
    plt.figure(figsize=(8, 4.5))
    plt.plot(x, y, color="black")
    plt.fill_between(x, y, where=(x <= -t_crit), color="#d9534f", alpha=0.5,
                     label=textos["rejeicao"].format(alpha=ALPHA))
    plt.fill_between(x, y, where=(x >= t_crit), color="#d9534f", alpha=0.5)
    plt.axvline(t_obs, color="#337ab7", lw=2, label=textos["t_observado"].format(t=t_obs))
    plt.title(textos["distribuicao_t"].format(gl=gl))
    plt.xlabel(textos["estatistica_t"])
    plt.ylabel(textos["densidade"])
    plt.legend()
    plt.tight_layout()
    plt.savefig(pasta / "grafico_2_regiao_rejeicao.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# 4) SIMULAÇÃO DE DIFERENTES CENÁRIOS
# ---------------------------------------------------------------------------
def simular_cenarios(idiomas=("pt", "en")):
    print("\n" + "=" * 70)
    print("SIMULAÇÃO DE DIFERENTES CENÁRIOS")
    print("=" * 70)

    cenarios = [
        # (n por grupo, efeito real, desvio padrão) - nomes em TEXTOS_CSV
        (50, -8.0, 15.0),
        (10, -8.0, 15.0),
        (50, 0.0, 15.0),
        (300, -3.0, 15.0),
        (50, -8.0, 30.0),
    ]

    resultados = []
    for i, (n, efeito, dp) in enumerate(cenarios):
        rng_c = np.random.default_rng(SEMENTE + i)
        med, plac = gerar_dados(n, n, efeito=efeito, desvio=dp, rng=rng_c)
        resultados.append((n, efeito, dp, teste_welch_manual(med, plac)))

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)

    for idioma in idiomas:
        textos = TEXTOS_CSV[idioma]
        linhas = []
        for nome, (n, efeito, dp, r) in zip(textos["cenarios"], resultados):
            valores = [
                nome, n, efeito, dp, round(r["dif"], 2), round(r["t"], 2),
                round(r["p"], 4), round(r["d_cohen"], 2),
                textos["rejeita"] if r["rejeita_h0"] else textos["nao_rejeita"],
            ]
            linhas.append(dict(zip(textos["colunas"], valores)))

        tabela = pd.DataFrame(linhas)
        pasta = PASTA_SAIDA / idioma
        pasta.mkdir(parents=True, exist_ok=True)
        tabela.to_csv(pasta / ARQUIVO_CSV[idioma], index=False)
        if idioma == idiomas[0]:
            print(tabela.to_string(index=False))

    print("\nObservações para a análise:")
    print("- B: com amostra pequena, o mesmo efeito pode não ser detectado.")
    print("- C: sem efeito real, esperamos não rejeitar H0 (mas com alpha=5%, ~5% das")
    print("  vezes rejeitaríamos por acaso: erro tipo I).")
    print("- D: um efeito pequeno pode ser significativo com amostra grande, mas a")
    print("  relevância clínica deve ser avaliada além do p-valor.")
    print("- E: maior dispersão reduz o d de Cohen e o poder do teste; nesta amostra")
    print("  ainda houve rejeição, mas com evidência bem mais fraca que no cenário A.")
    print("- A diferença observada varia em torno do efeito real por causa da")
    print("  variabilidade amostral (mude SEMENTE para ver outros resultados).")


# ---------------------------------------------------------------------------
# 5) PODER DO TESTE (Monte Carlo) - quantos pacientes são necessários?
# ---------------------------------------------------------------------------
def poder_do_teste(n, efeito, desvio=15.0, n_sim=2000, alpha=ALPHA, semente=SEMENTE):
    """Proporção de simulações em que H0 é rejeitada = poder (se efeito != 0)."""
    rng_p = np.random.default_rng(semente)
    rejeicoes = 0
    for _ in range(n_sim):
        med, plac = gerar_dados(n, n, efeito=efeito, desvio=desvio, rng=rng_p)
        _, p = stats.ttest_ind(med, plac, equal_var=False)
        if p < alpha:
            rejeicoes += 1
    return rejeicoes / n_sim


def analise_de_poder(idiomas=("pt", "en")):
    print("\n" + "=" * 70)
    print("PODER DO TESTE (simulação Monte Carlo, 2000 repetições)")
    print("=" * 70)

    tamanhos = [10, 20, 30, 50, 80, 120, 200]
    efeitos = [-3.0, -5.0, -8.0]

    resultados = {}
    for ef in efeitos:
        poderes = [poder_do_teste(n, ef) for n in tamanhos]
        resultados[ef] = poderes
        print(f"Efeito {ef:>4.0f} mmHg -> " +
              " | ".join(f"n={n}: {p:.2f}" for n, p in zip(tamanhos, poderes)))

    for idioma in idiomas:
        textos = TEXTOS[idioma]
        pasta = PASTA_SAIDA / idioma
        pasta.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(8, 5))
        for ef, poderes in resultados.items():
            plt.plot(tamanhos, poderes, marker="o", label=textos["efeito"].format(ef=ef))

        plt.axhline(0.8, color="gray", ls="--", label=textos["poder_desejado"])
        plt.title(textos["titulo_poder"])
        plt.xlabel(textos["tamanho_amostra"])
        plt.ylabel(textos["poder"])
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(pasta / "grafico_3_poder_do_teste.png", dpi=150)
        plt.close()


# ---------------------------------------------------------------------------
# 6) EXECUÇÃO (linha de comando)
# ---------------------------------------------------------------------------
def gerar_graficos(idiomas=("pt", "en")):
    """Cenário base (gráficos 1 e 2) + análise de poder (gráfico 3)."""
    cenario_base(idiomas)
    analise_de_poder(idiomas)
    for idioma in idiomas:
        print(f"\nGráficos ({idioma}) salvos em: {(PASTA_SAIDA / idioma).resolve()}")


def gerar_csv(idiomas=("pt", "en")):
    """Simulação dos cenários A-E -> tabela de cenários (.csv) em cada idioma."""
    simular_cenarios(idiomas)
    for idioma in idiomas:
        caminho = PASTA_SAIDA / idioma / ARQUIVO_CSV[idioma]
        print(f"\nTabela ({idioma}) salva em: {caminho.resolve()}")


def main():
    global PASTA_SAIDA
    parser = argparse.ArgumentParser(
        description="Teste t de Welch (diferença entre médias) com dados sintéticos de saúde."
    )
    parser.add_argument(
        "comando", nargs="?", default="tudo", choices=["graficos", "csv", "tudo"],
        help="graficos = só os .png | csv = só a tabela de cenários | tudo (padrão)",
    )
    parser.add_argument(
        "--saida", default="resultados",
        help="pasta onde os arquivos são salvos (padrão: resultados)",
    )
    parser.add_argument(
        "--lang", choices=["pt", "en", "both"], default="both",
        help="idioma dos gráficos e da tabela: pt, en ou both (padrão: ambos)",
    )
    args = parser.parse_args()

    PASTA_SAIDA = Path(args.saida)
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

    idiomas = ("pt", "en") if args.lang == "both" else (args.lang,)
    if args.comando in ("graficos", "tudo"):
        gerar_graficos(idiomas)
    if args.comando in ("csv", "tudo"):
        gerar_csv(idiomas)


if __name__ == "__main__":
    main()
