# Banc CPU, graine 42

Mesures dans un environnement Linux x86-64 hébergé, processeur déclaré
AMD EPYC 9V45, 9 processeurs logiques visibles, environ 2 596 MHz déclarés.
GCC 14.2.0, options identiques pour les deux chemins de calcul,
`-std=c11 -O2 -Wall -Wextra -Werror -fPIC -shared -lm`. Charge moyenne à
une minute de 0,59 puis 0,84. Température inaccessible. Voir
[machine.json](../experiments/machine.json).

Après 100 appels d’échauffement, doublement de K à partir de 1 jusqu’au lot
de référence d’au moins 100 ms, avec plafond de 2²⁴. K retenu de 4 096 pour
toutes les paires. Chaque variante et sa référence sont ensuite échauffées
100 fois avant les trois campagnes de dix paires. Le premier lot de chaque
paire alterne entre la référence et la variante.

Le lot parcourt dans l’ordre les images propres 0 à 4 095 déjà normalisées.
CLOCK_MONOTONIC encadre la propagation C et l’accumulation pondérée des dix
sorties. La vérification de la somme, les allocations, fichiers, reconstructions,
conversions et affichages restent hors mesure. Les temps par appel représentent
la durée du lot divisée par K.

| Bits | Échelle | FP32 en µs, médiane [min – max] | Variante en µs, médiane [min – max] |
|---|---|---:|---:|
| 8 | globale | 38,12 [35,82 – 51,19] | 38,79 [36,32 – 43,39] |
| 8 | couche | 37,89 [35,73 – 41,74] | 37,34 [35,57 – 43,69] |
| 4 | globale | 38,44 [36,66 – 53,66] | 39,94 [36,64 – 47,88] |
| 4 | couche | 38,58 [35,38 – 47,30] | 38,72 [35,72 – 52,30] |
| 2 | globale | 40,29 [37,04 – 111,97] | 39,82 [37,37 – 63,34] |
| 2 | couche | 38,79 [36,80 – 52,99] | 38,63 [36,70 – 43,40] |

Chaque cellule résume 30 lots. La référence elle-même varie selon les lots.
Les six variantes utilisent le même calcul FP32 et aucune accélération
systématique ne ressort. Le maximum de 111,97 µs est conservé.
[Lots bruts](../experiments/bench.csv) · [Statistiques](../experiments/timing.csv)

Le budget du [rapport](../RAPPORT.md) décrit une inférence isolée sur Pico.
La campagne sur PC conserve des milliers d’images en mémoire. Elle ne mesure
ni Raspberry Pi, ni RP2040, ni énergie.
