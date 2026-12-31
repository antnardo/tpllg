"""
Ce que valent la moyenne et l'écart-type estimés sur N mesures : dix mille
séries simulées, la moyenne et l'écart-type de leurs N premières mesures, et
la dispersion de ces deux estimations d'une série à l'autre. Voir
doc/incertitudes.md.
"""

import matplotlib.pyplot as plt
import numpy as np

M, S = 9.81, 0.03  # la loi des mesures : moyenne et écart-type vrais, en m/s²
NMAX, SERIES = 100, 10_000

rng = np.random.default_rng(0)
mesures = rng.normal(M, S, (SERIES, NMAX))

# la moyenne et l'écart-type (à N - 1) des N premières mesures, pour toutes les séries à la fois
N = np.arange(2, NMAX + 1)
ecarts = mesures - M  # centrées : les sommes cumulées restent petites, donc précises
somme, carres = np.cumsum(ecarts, axis=1)[:, 1:], np.cumsum(ecarts**2, axis=1)[:, 1:]
moyennes = M + somme / N
ecarts_types = np.sqrt((carres - somme**2 / N) / (N - 1))

print("  N   dispersion de m   s/sqrt(N)   dispersion de s   s/sqrt(2(N-1))")
for n in (2, 5, 10, 30, 100):
    dm, ds = moyennes[:, n - 2].std(), ecarts_types[:, n - 2].std()
    print(
        f"{n:3d}   {dm:.4f}            {S / np.sqrt(n):.4f}"
        f"      {ds:.4f} ({100 * ds / S:2.0f} %)     {S / np.sqrt(2 * (n - 1)):.4f}"
    )

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
cas = (
    ("moyenne m (m/s²)", moyennes, M, S / np.sqrt(N), "± s/√N"),
    ("écart-type s (m/s²)", ecarts_types, S, S / np.sqrt(2 * (N - 1)), "± s/√(2(N − 1))"),
)
for ax, (nom, estimations, vraie, theorie, formule) in zip(axes, cas):
    centre, dispersion = estimations.mean(axis=0), estimations.std(axis=0)
    ax.plot(N, estimations[:3].T, color="gray", linewidth=0.8, label=["trois séries", None, None])
    ax.fill_between(
        N, centre - dispersion, centre + dispersion, color="tab:orange", alpha=0.4, label="± 1 écart-type"
    )
    ax.plot(N, vraie + theorie, "k--", linewidth=1, label=formule)
    ax.plot(N, vraie - theorie, "k--", linewidth=1)
    ax.axhline(vraie, color="darkred", label="valeur vraie")
    ax.set_xlabel("nombre de mesures N")
    ax.set_ylabel(nom)
    ax.set_xlim(2, NMAX)
    ax.legend(fontsize=9)
fig.tight_layout()
plt.savefig("incertitudes_fluctuations.pdf")
plt.show()
