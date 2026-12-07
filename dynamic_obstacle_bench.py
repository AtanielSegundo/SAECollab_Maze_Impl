import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Configuração global para garantir textos, eixos e grades em preto sólido
plt.rcParams["text.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"

# Dicionário mapeando o nome legível ao respectivo arquivo CSV
arquivos = {
    "SaeCollabNet"             : "./to_send/saecollab_metrics.csv",
    "Densa 4 camadas"          : "./to_send/dense_4_layers_metrics.csv",
    "SaeCollabNet (sem estado)": "./to_send/saecollab_no_state.csv",
    "Densa 2 camadas"          : "./to_send/dense_2_layers_metrics.csv",
}

fig, ax = plt.subplots(figsize=(10, 6))

# Cores distintas para as 4 curvas
cores = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

for (nome, caminho), cor in zip(arquivos.items(), cores):
    try:
        df = pd.read_csv(caminho)
        
        # Seleciona a métrica de sucesso disponível
        metrica = "eval_success" if "eval_success" in df.columns and df["eval_success"].notnull().sum() > 0 else "success_rate"
        
        # Remove linhas onde a métrica é NaN (essencial para dados de avaliação esparsos)
        df_clean = df.dropna(subset=[metrica]).copy()
        
        if df_clean.empty:
            print(f"Aviso: O arquivo '{caminho}' não possui dados válidos para '{metrica}'.")
            continue

        # Eixo X: Episódios em milhares (episode / 1000)
        x = df_clean["episode"] / 1000.0
        
        # Converte para porcentagem se estiver em escala de 0 a 1
        y = df_clean[metrica] * 100 if df_clean[metrica].max() <= 1.0 else df_clean[metrica]
        
        # Suavização com média móvel para formar a curva contínua
        y_smooth = y.rolling(window=5, min_periods=1).mean()
        
        # Plota a linha contínua
        ax.plot(x, y_smooth, label=nome, color=cor, linewidth=1.8, marker='o', markersize=3)
        
    except FileNotFoundError:
        print(f"Aviso: Arquivo '{caminho}' não encontrado. Certifique-se de que ele está no diretório.")

# Linhas verticais pontilhadas indicando os momentos de inserções
insercoes = [73, 112, 151]
for pos in insercoes:
    ax.axvline(x=pos, color="black", linestyle=":", linewidth=1.2, alpha=0.6)

# Texto de identificação das inserções
ax.text(75, 33, "inserções", color="black", fontsize=9, style="italic")

# Títulos e rótulos dos eixos
ax.set_title("Treinamento", fontsize=13, loc="left", pad=15, color="black")
ax.set_xlabel("Episódio (mil)", fontsize=11, color="black")
ax.set_ylabel("Sucesso na validação com obstáculos (%)", fontsize=11, color="black")

# Limites dos eixos idênticos à referência
ax.set_xlim(-5, 210)
ax.set_ylim(30, 105)

# Grades e eixos estilizados em preto sólido
ax.yaxis.grid(True, color="black", linestyle="-", linewidth=0.35, alpha=0.5)
ax.xaxis.grid(True, color="black", linestyle="-", linewidth=0.35, alpha=0.5)
ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")
ax.spines["left"].set_linewidth(1)
ax.spines["bottom"].set_linewidth(1)

# Legenda limpa no canto inferior direito
ax.legend(loc="lower right", frameon=False, fontsize=10, labelcolor="black")

plt.tight_layout()
plt.savefig("treinamento_comparativo_modelos.png", dpi=300)
plt.show()