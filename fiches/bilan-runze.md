# Bilan individuel — Runze Yuan

- Nom et groupe : Runze Yuan, groupe Rata
- Rôle : outils du dépôt, premier neurone et règle de Widrow–Hoff
- Mes vérifications se relancent avec `python3 -m unittest tests.test_pas_wh -v`

## Travail réalisé et traces Git

Dans ce dépôt, mes commits d’octobre apparaissent sous le nom 袁润泽, à cause
de la configuration Git de mon poste à ce moment-là.

- 1800c73 : `init_weights`, `compute_score`, `predict` et `update` dans
  `src/perceptron.py`, avec `tests/test_perceptron.py`.
- 61bf0ab : fiche `fiches/predis_avant_de_lancer.md`.
- 89b27a4 : `count_errors` et `train` dans `src/training.py`, avec
  `tests/test_training.py`.
- Dans notre premier dépôt `LeslieY0919/perceptron_aatr`, 4e0d562 (lecture des
  motifs) et 3f9f644 (Widrow–Hoff, perte, quantité η‖[x,1]‖², tests).
- Sur la branche `bilan/runze` : cette fiche et `tests/test_pas_wh.py`.
- Sur la branche `qualite/controles-et-reprise` : contrôles de cohérence des
  CSV dans `src/verify.py`, `tests/test_verify.py` et CI sous trois versions
  de Python.

Pour les étapes 2 à 4, la quantification et le banc de ce dépôt, l’aide reçue
est décrite dans [ai-usage.md](../experiments/ai-usage.md).

## Aides utilisées et vérifications

Un assistant d’IA m’a aidé pour le code de mes commits d’octobre (il est
indiqué comme coauteur dans leurs messages). Pour cet essai, il m’a aidé à
écrire le balayage des pas, le test et la mise en forme de cette fiche. Il
m’a aussi aidé à écrire les contrôles de `src/verify.py` et leurs tests.

Vérifications faites :

- le calcul à la main de la partie « Avant mon essai » donne −1,274, comme
  `test_paper_gap_after_one_correction` ;
- `make verify` passe sur mon poste (macOS, Python 3.10) : 39 tests au moment
  de l’essai, 48 depuis l’ajout des contrôles d’archives, puis « Archives
  vérifiées ». Aucun fichier du manifeste n’est modifié ;
- les quatre nouveaux tests passent aussi avec Python 3.13 et 3.14, donc ces
  résultats ne dépendent pas de la version de Python entre 3.10 et 3.14.

## Une fonction que je sais expliquer : `wh_step`

Figure correspondante : [wh.png](../figures/wh.png), mesures dans
`experiments/wh.csv`.

`wh_step(model, x, digit, eta)` fait une correction de Widrow–Hoff.

1. `scores(model, x)` calcule a = Σ wⱼxⱼ + b avec les poids actuels.
2. `deltas` contient δ = a − d. Tous les δ sont calculés avant de changer un
   seul poids, sinon une sortie serait corrigée avec un réseau déjà modifié.
3. Chaque poids reçoit −ηδxⱼ et le biais −ηδ. Un pixel éteint (xⱼ = 0) ne
   change pas son poids.

Différence avec `update` de `src/perceptron.py`, que j’ai écrite à l’étape 1 :
le perceptron utilise e = d − ŷ, qui vaut −1, 0 ou 1, donc il ne corrige plus
dès que la décision est juste. Widrow–Hoff utilise le score lui-même et
continue à corriger tant que a ≠ d. Autre différence : `update` renvoie de
nouvelles listes, alors que `wh_step` modifie le modèle reçu. C’est pour cela
que mes tests repartent d’un modèle neuf avec `start_model()`.

## Un test que j’ai compris : `test_wh_even_when_correct`

Dans `tests/test_motifs.py`. Le modèle est w = [0,6 ; 0,2], b = 0, l’entrée
x = [1, 0], la cible 1 et η = 0,01. Le score vaut 0,6. Il dépasse le seuil
0,5, donc la décision est déjà juste et le perceptron ne changerait rien.
Widrow–Hoff calcule δ = 0,6 − 1 = −0,4 et ajoute 0,004 : w₀ = 0,604 et
b = 0,004. Le poids w₁ reste exactement 0,2 car x₁ = 0, d’où `assertEqual`
pour lui et `assertAlmostEqual` pour les deux autres, qui sont des flottants
calculés. Ma formule donne le même résultat : δ' = −0,4 × 0,98 = −0,392, et
le nouveau score est bien 0,604 + 0,004 = 0,608.

Limite de ce test : il n’a qu’une sortie. Il ne peut donc pas voir si les δ
de plusieurs sorties sont calculés avant les modifications.

## Une correction que je peux justifier

Dans mon code de l’étape 2 (3f9f644, fonction `perte`), le carré de l’écart
est écrit `ecart * ecart` et non `ecart ** 2`. En Python, `1e200 * 1e200`
donne `inf`, alors que `1e200 ** 2` lève `OverflowError`. Avec le produit,
une perte qui explose reste un nombre que la boucle peut tester et signaler.

Dans ce dépôt, `evaluate` utilise `**2`. Je l’ai essayé avec un pas absurde,
`fit_wh(digits()[:2], eta=1e80)` : l’arrêt arrive sous la forme
`OverflowError (34, 'Result too large')` et non avec le message « Perte
divergente ». `OverflowError` est une sorte d’`ArithmeticError`, donc l’arrêt
reste attrapé de la même façon. Je n’ai pas modifié `src/motifs.py`, qui fait
partie du manifeste des mesures. Je le signale seulement, et le test
`test_absurd_step_still_stops` en garde la trace.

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

Essai du 21 décembre 2026, après le commit de la prévision (874964d).

**Commandes**, depuis la racine du dépôt :

```bash
python3 -m unittest tests.test_pas_wh -v
python3 - <<'EOF'
from src.data import digits
from src.motifs import fit_wh
for eta in (0.01, 0.05, 0.10, 0.12, 0.13, 0.135, 0.136, 0.20):
    try:
        _, history = fit_wh(digits()[:2], eta=eta)
        print(eta, history[-1][0], history[-1][1], max(row[1] for row in history))
    except ArithmeticError as error:
        print(eta, error)
EOF
```

**Un motif présenté seul.** Prévision 1 confirmée.

| Motif | η | Facteur prévu | Rapport mesuré sur 5 corrections | Écarts mesurés |
|---|---:|---:|---:|---|
| 0 | 0,01 | 0,83 | 0,8300 | −0,7844 → −0,6511 → −0,5404 |
| 1 | 0,01 | 0,90 | 0,9000 | −1,3728 → −1,2355 → −1,1119 |
| 0 | 0,12 | −1,04 | −1,0400 | −0,7844 → +0,8158 → −0,8484, puis −5,57 après 50 corrections |
| 1 | 0,10 | 0,00 | 0,0000 | −1,3728 → −1,1 × 10⁻¹⁶ |

**La boucle `fit_wh` sur les deux motifs.**

| η | Résultat | Époques | Perte finale | Plus grande perte |
|---:|---|---:|---:|---:|
| 0,01 | converge | 49 | 0,0000864 | 0,6249 (départ) |
| 0,05 | converge | 8 | 0,0000667 | 0,6249 (départ) |
| 0,10 | converge | 10 | 0,0000730 | 0,6249 (départ) |
| 0,12 | converge | 24 | 0,0000810 | 0,6249 (départ) |
| 0,13 | converge | 50 | 0,0000444 | 0,8845 |
| 0,135 | converge | 345 | 0,0000749 | 2 006,8 |
| 0,136 à 0,20 | `ArithmeticError` | — | — | plus de 10⁶ |

Prévision 2 confirmée sur ses trois points : 10 époques au lieu de 49 à
η = 0,10, convergence à 0,12 alors que 17 × 0,12 > 2, arrêt à 0,20. La limite
que je ne savais pas placer se trouve entre 0,135 et 0,136 pour la graine 42.

**Ce que je n’avais pas prévu.**

- Un pas plus grand n’est pas toujours plus rapide : 8 époques à 0,05, mais
  10 à 0,10, 24 à 0,12 et 50 à 0,13. À partir de 0,13 la perte remonte
  au-dessus de sa valeur de départ avant de redescendre.
- L’ordre de présentation compte. Avec les mêmes poids de départ et η = 0,15,
  `fit_wh` (ordre mélangé à chaque époque) diverge, alors que l’ordre fixe
  0 puis 1 passe sous 0,0001 en 38 époques. En ordre fixe, la boucle converge
  encore à 0,158 (393 époques), reste à L = 113 après 1 000 époques à 0,159 et
  dépasse 10⁶ à l’époque 428 pour 0,16. Ces valeurs se relancent avec
  `fixed_order_loss` de `tests/test_pas_wh.py`.
- À η = 0,13, sur les 30 premières époques, la perte baisse aux 15 époques
  où l’ordre se répète. Elle est multipliée par 1,5 à 2,5 aux 7 époques où
  l’ordre passe de « 0 puis 1 » à « 1 puis 0 » (époques 2, 7, 9, 14, 17, 22
  et 25), et reste presque égale (× 0,96 à × 1,04) aux 7 passages inverses.

**Explication de l’écart.** La condition η(n + 1) < 2 parle d’un seul motif
répété. Dans la boucle, la correction d’un motif déplace aussi le score de
l’autre par les 4 pixels communs et le biais, donc les deux écarts ne sont
pas indépendants. Mon explication de la limite plus basse avec mélange est
que le mélange casse l’alternance régulière 0, 1, 0, 1 : à chaque changement
d’ordre, un même motif est corrigé deux fois de suite. C’est une explication
cohérente avec les mesures, pas une démonstration.

**Une difficulté rencontrée.** Le premier lancement du script d’essai a
échoué avec `ModuleNotFoundError: No module named 'src'`, parce qu’il était
lancé comme un fichier isolé, hors de la racine du dépôt. Les modules
s’importent sous la forme `src.motifs`. Il faut donc lancer depuis la racine,
comme dans les commandes ci-dessus.

## Limites et prochain test indépendant

- Une seule graine (42), deux motifs fixes. La limite 0,135 / 0,136 dépend de
  la suite d’ordres tirée par cette graine. Ce n’est pas une règle générale.
- Le seuil 10⁶ et la limite de 1 000 époques décident de ce que j’appelle
  « diverger ». À 0,159 en ordre fixe, la boucle ne fait ni l’un ni l’autre.
- Prochain test : garder les poids de départ, changer seulement la graine du
  mélange (par exemple 43 et 44) et regarder si la limite bouge. Ensuite,
  refaire le calcul du facteur pour les dix motifs.

## Points que je ne comprends pas encore

- En ordre fixe, la limite mesurée (entre 0,158 et 0,159) tombe là où le
  produit des deux facteurs (1 − 17η)(1 − 10η) vaut 1, c’est-à-dire
  η = 27/170 ≈ 0,1588. Je constate la coïncidence, mais je ne sais pas
  encore la démontrer.
- Je ne sais pas expliquer pourquoi la perte remonte au passage de
  « 0 puis 1 » à « 1 puis 0 », et presque pas dans l’autre sens.

## Relecture croisée

Pas encore faite. Je propose `tests/test_pas_wh.py` à la relecture d’un autre
membre du groupe et je remplirai cette partie après sa remarque.
