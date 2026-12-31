"""
Le diagramme de Bode d'un circuit RLC, des signaux enregistrés au modèle
ajusté : vingt-cinq enregistrements de l'entrée et de la sortie, de 16 Hz à
70 kHz, dans donnees/bode_rlc. Voir doc/bode.md.

Les mesures sont réelles, faites en TP. Pour alléger les fichiers, chaque
point est la moyenne de vingt points voisins de l'enregistrement d'origine.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tpllg.ajustement import curve_fit_complex, curvefit, residus_complexes, resume_parametres
from tpllg.bode import tracer_bode
from tpllg.fichiers import lire_csv
from tpllg.signaux import frequence_pic
from tpllg.traitement import fonction_transfert

DOSSIER = Path(__file__).resolve().parent / "donnees" / "bode_rlc"


def sinus(t, a, b, f, offset):
    return a * np.cos(2 * np.pi * f * t) + b * np.sin(2 * np.pi * f * t) + offset


def mesurer_frequence(t, e):
    """La fréquence de l'entrée, par l'ajustement d'une sinusoïde. Le pic de la FFT, connu
    à l'inverse de la durée près, ne sert que de valeur de départ."""
    depart = frequence_pic(t, e)
    pfit, _, _ = curvefit(sinus, t, e, p0=[e.std(), e.std(), depart, e.mean()])
    return pfit[2]


# 1. une fréquence et une fonction de transfert par enregistrement
f, H = [], []
for fichier in sorted(DOSSIER.glob("*.csv")):
    t, e, s = lire_csv(fichier)
    f.append(mesurer_frequence(t, e))
    H.append(fonction_transfert(t, e, s, f[-1]))
f, H = np.array(f), np.array(H)
G, phi = abs(H), np.angle(H)


# 2. le modèle, ajusté sur le gain et la phase ensemble
def passe_bande(f, H0, f0, Q):
    return H0 / (1 + 1j * Q * (f / f0 - f0 / f))


# à 70 kHz, la sortie (2,4 mV) est plus petite que le pas de numérisation (5 mV)
fiables = f < 50e3
pfit, err, chi2 = curve_fit_complex(
    passe_bande,
    f[fiables],
    norm=G[fiables],
    phase=phi[fiables],
    p0=[0.5, 1500, 5],  # lus sur les mesures : le maximum, sa fréquence, f0 sur la largeur à -3 dB
    datayerrors=(0.02 * G[fiables], np.radians(2)),  # estimées, faute de les connaître
)
print(resume_parametres(("H0", "f0", "Q"), pfit, err, unites=("", "Hz", "")))
print(f"chi2 réduit = {chi2:.2f}")

# 3. les résidus, puis le point écarté
res_G, res_phi = residus_complexes(passe_bande, f, G, phi, pfit)
print(f"résidus : {100 * res_G[fiables].std():.1f} % sur |H|, {res_phi[fiables].std():.1f}° sur la phase")
ecart = 20 * np.log10(G[-1] / abs(passe_bande(f[-1], *pfit)))
print(f"à {f[-1] / 1e3:.0f} kHz : {ecart:.1f} dB d'écart au modèle")

# 4. les composants annoncés : R = 100 ohms, L = 0,1 H, C = 100 nF
R, L, C = 100, 0.1, 100e-9
H0, f0, Q = pfit
print(f"f0 = {f0:.0f} Hz, contre {1 / (2 * np.pi * np.sqrt(L * C)):.0f} Hz annoncés")
print(f"Q / H0 = {Q / H0:.1f}, contre {np.sqrt(L / C) / R:.1f}")
print(f"résistance totale : R / H0 = {R / H0:.0f} ohms")

tracer_bode(
    f,
    G,
    phi,
    passe_bande,
    pfit,
    err,
    noms=("$H_0$", "$f_0$", "$Q$"),
    unites=("", "Hz", ""),
    fichier="bode_rlc.pdf",
)
plt.show()
