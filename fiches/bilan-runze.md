# Bilan individuel — Runze Yuan

- Nom et groupe : Runze Yuan, groupe Rata
- Les autres rubriques (travail réalisé, aides, fonction expliquée, limites,
  point non compris) sont remplies après l’essai, plus bas dans cette fiche.

## Avant mon essai

Prévision écrite et commitée le 21 décembre 2026, avant de lancer l’essai.

**Ce que je modifie.** Un seul paramètre : le pas η de Widrow–Hoff
(argument `eta` de `wh_step` et de `fit_wh` dans `src/motifs.py`), sur les
deux motifs 0 et 1. La graine 42, les poids de départ, le biais −0,5 et le
seuil de perte 0,0001 ne changent pas. Je ne touche à aucun fichier de `src/`.

**Petit calcul.** Une correction sur un exemple x de cible d ajoute −ηδ à
chaque poids dont le pixel vaut 1 et au biais, avec δ = a − d. Si le motif a
n pixels allumés, le score du même exemple devient

    a' = a − ηδ(n + 1)        donc        δ' = δ × (1 − η(n + 1))

Je le vérifie sur l’exemple du sujet, x = [1, 0], w = [0,2 ; −0,1], b = −0,5,
d = 1, η = 0,01. Ici n + 1 = 2 et δ = −0,3 − 1 = −1,3.

- Par la formule : δ' = −1,3 × (1 − 0,02) = −1,274.
- Par les poids : w₀ = 0,2 + 0,013 = 0,213, b = −0,5 + 0,013 = −0,487,
  a' = 0,213 − 0,487 = −0,274, donc δ' = −0,274 − 1 = −1,274. Même valeur.

Le 0 a 16 pixels allumés (n + 1 = 17), le 1 en a 9 (n + 1 = 10). Ils ont
4 pixels en commun. Le facteur 1 − η(n + 1) vaut donc :

| η | Facteur du 0 | Facteur du 1 |
|---:|---:|---:|
| 0,01 | 0,83 | 0,90 |
| 0,10 | −0,70 | 0,00 |
| 0,12 | −1,04 | −0,20 |
| 0,20 | −2,40 | −1,00 |

**Prévision 1, un motif présenté seul.** Avec le 0 seul, l’écart est
multiplié par 0,83 à chaque correction pour η = 0,01. Pour η = 0,12 il change
de signe et grossit de 4 % à chaque correction : il ne revient jamais vers 0.
La limite est η = 2/17 ≈ 0,1176. Avec le 1 seul et η = 0,10, l’écart tombe à
zéro dès la première correction, à l’arrondi près.

**Prévision 2, la vraie boucle `fit_wh` sur les deux motifs.**

- À η = 0,10 la perte passe sous 0,0001 en moins d’époques qu’à 0,01
  (49 époques dans `experiments/wh.csv`).
- À η = 0,12 la condition est dépassée pour le 0 mais pas pour le 1. La
  correction du 1 change aussi le score du 0, par les 4 pixels communs et le
  biais. Je prévois que la boucle converge encore.
- À η = 0,20 les deux facteurs valent −1 ou moins. Je prévois que `fit_wh`
  s’arrête sur `ArithmeticError` (perte au-dessus de 10⁶).
- Entre 0,12 et 0,20 je ne sais pas placer la limite. Je la chercherai par
  pas de 0,01.

Ce qui me donnerait tort : une divergence à 0,12, ou une convergence à 0,20.

## Après mon essai

À remplir après l’essai : commande, entrée, résultat attendu, résultat mesuré
et explication de l’écart.

## Relecture croisée

À remplir après la relecture par un autre membre.
