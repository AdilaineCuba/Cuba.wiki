Welcome to the Cuba wiki!
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom
from scipy.special import gamma as gamma_func

# --- Parâmetros da posteriori ---
alpha_post = 109    # alpha da distribuição posteriori de lambda
beta_post = 98      # beta da distribuição posteriori de lambda
n_future = 50       # número de observações futuras (X̃_i)
theta_emv = 0.08    # estimativa clássica de theta (EMV)

# --- Função da densidade preditiva marginal (forma analítica aproximada) ---
def predictive_density(t):
    coef = gamma_func(alpha_post + n_future) / (gamma_func(alpha_post) * gamma_func(n_future))
    return coef * (beta_post ** alpha_post) * (t ** (n_future - 1)) / ((t + beta_post) ** (alpha_post + n_future))

# --- Valores para o eixo x (para T̃ contínuo) ---
t_values = np.linspace(0.01, 10, 500)
p_t = predictive_density(t_values)

# --- Distribuição binomial clássica ---
x_binom = np.arange(0, 51)
binom_pmf = binom.pmf(x_binom, 50, theta_emv)

# --- Plot ---
plt.figure(figsize=(10, 6))
plt.plot(t_values, p_t, label="Densidade preditiva de T̃ (Bayesiana)", color='blue')
plt.bar(x_binom / 6.25, binom_pmf, width=0.1, alpha=0.6, label="Binomial(50, 0.08)", color='orange')  # ajustado para o eixo
plt.xlabel("T̃")
plt.ylabel("Densidade / Probabilidade")
plt.title("Comparação: Densidade preditiva (Bayes) vs Binomial clássica")
plt.legend()
plt.grid(True)
plt.tight_layout()

# --- Salvar imagem ---
plt.savefig("comparacao_densidade_preditiva.png")
plt.show()

