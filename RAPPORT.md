# Du pixel à la prédiction

**INEM · CY Tech · 20 décembre 2026**

Sur les 10 000 images de test, la reconnaissance en FP32 va de **92,34 à 92,48 %**.
À 8 bits, aucune des douze comparaisons ne perd un point. À 4 bits, trois
comparaisons sur douze franchissent ce seuil. À 2 bits, toutes le franchissent.

## 1. Que vaut un apprentissage sans erreur sur deux motifs ?

![Apprentissage et variantes](figures/perceptron.png)

Au départ, les deux scores sont négatifs et seul le 1 est mal classé.
Après quatre époques, le score du 1 atteint +0,0272, juste au-dessus du seuil de décision.
Il suffit d’inverser cinq pixels pour que 44 des 50 copies du 1 soient mal classées, contre aucune du 0 à ce niveau de bruit.
Ces variantes proviennent de deux dessins fixes et ne permettent pas de conclure sur d’autres écritures.

Les neuf pixels actifs du 1 et le biais lui font gagner 0,10 par correction.
Le 0 partage quatre de ces pixels, il gagne 0,05 avec le biais.
Comme son score reste négatif, le 0 ne déclenche jamais de correction,
quel que soit son rang pendant ces quatre époques. À 100 %, on obtient
le complément exact des 48 pixels. Les 50 copies d’un chiffre sont alors identiques.

## 2. Que change Widrow–Hoff ?

![Perte et erreurs au bruit](figures/wh.png)

| Méthode | Chiffre | Score | Décision | Erreur à 10 % | à 30 % | à 50 % |
|---|---:|---:|---:|---:|---:|---:|
| Perceptron | 0 | −0,5844 | 0 | 0 % | 0 % | 4 % |
| Perceptron | 1 | +0,0272 | 1 | 88 % | 100 % | 100 % |
| Widrow–Hoff | 0 | +0,0084 | 0 | 0 % | 6 % | 12 % |
| Widrow–Hoff | 1 | +0,9834 | 1 | 4 % | 52 % | 88 % |

Avec les mêmes poids de départ, le même ordre initial et les mêmes copies,
Widrow–Hoff atteint L = 0,00008636 à l’époque 49.
Le score du 1 se situe à 0,4834 de son seuil de 0,5 et l’erreur à 10 % tombe à 4 %.
Le 0 résiste moins bien à 30 et 50 % qu’avec le perceptron.
La baisse de la perte quadratique ne garantit donc pas un gain de robustesse pour chaque classe.

## 3. Dix sorties et une seule décision

![Courbe et confusion](figures/ten.png)

| Chiffre réel | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prédiction propre | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| Copies correctes sur 50 | 35 | 43 | 42 | 41 | 41 | 35 | 39 | 46 | 43 | 41 |

À la limite des 1 000 époques, les dix décisions sont justes mais la perte de 0,00011527 dépasse encore 0,0001.
Le réseau reconnaît **406 variantes sur 500, soit 81,2 %**.
La confusion dominante envoie huit 6 vers le 8, contre seulement trois 8 vers le 6.
Les dix modèles de caractères ne couvrent pas la variété des tracés manuscrits.

## 4. MNIST et rétropropagation

Les 784 intensités divisées par 255 alimentent 100 neurones cachés puis
10 sorties sigmoïdes. Pour chaque erreur en sortie, la dérivée de la sigmoïde
module la correction. Chaque neurone caché reçoit la somme des dix corrections
pondérées par ses anciennes connexions, puis applique sa propre dérivée.
Changer W2 trop tôt ferait intervenir deux états du réseau dans un seul gradient.

![Pertes des quatre apprentissages](figures/mnist.png)

Les images train 0 à 4 999 servent à l’apprentissage en ligne, les images
5 000 à 5 999 à la sélection. À chaque époque, le programme mélange les
indices d’apprentissage puis recalcule les deux pertes à poids fixes. La
cinquième époque minimise la perte de validation pour les quatre essais.
Le pilote reste hors du test. La campagne utilise le pas imposé de 0,3.

| Graine | Pas | 1re époque¹ | Train | Validation | Test propre | Test bruité |
|---|---:|---:|---:|---:|---:|---:|
| 42, pilote | 0,01 | 325 ms | 80,72 % | 80,50 % | — | — |
| 42 | 0,3 | 288 ms | 96,68 % | 92,90 % | 92,45 % | 81,24 % |
| 43 | 0,3 | 321 ms | 96,54 % | 93,10 % | 92,48 % | 83,83 % |
| 44 | 0,3 | 294 ms | 96,46 % | 92,10 % | 92,34 % | 80,78 % |

¹ Durée de la boucle C d’apprentissage seule, hors mélange et évaluation,
arrondie à la milliseconde. Le temps varie selon la charge.

![Dix premiers exemples du test](figures/examples.png)

L’image d’indice 8 est un 5. Les trois graines le classent comme un 6.
Ces dix exemples consécutifs illustrent une erreur réelle. Les taux ci-dessus
portent sur les 10 000 images, avec le même masque par image pour toutes les
variantes. Aucun poids de secours n’entre dans les résultats.

## 5. Quand la précision devient-elle insuffisante ?

![Reconnaissance selon les bits](figures/quantization.png)

Pour chaque matrice ou pour les deux ensemble, Q = 2^(B−1) − 1 et
s = max|w| / Q, avec s = 1 si tous les poids sont nuls. Le code est l’entier
le plus proche de w/s, borné à [−Q, Q]. À mi-distance, on s’éloigne de zéro.
Par exemple, −0,5 donne −1. À 2 bits, les seuls codes employés sont −1, 0 et 1.
Le calcul réutilise les poids reconstruits s × code et les biais FP32 inchangés.

**Premier niveau testé avec une baisse d’au moins un point** par rapport au FP32
de la même graine dans la même condition, en descendant de 32 à 8, 4 puis 2 bits.

| Graine | Propre, global | Propre, par couche | Bruit, global | Bruit, par couche |
|---|---:|---:|---:|---:|
| 42 | 4 bits | 2 bits | 2 bits | 2 bits |
| 43 | 4 bits | 2 bits | 2 bits | 4 bits |
| 44 | 2 bits | 2 bits | 2 bits | 2 bits |

La [prévision](experiments/hypothesis.md) est réfutée dans sa forme générale.
À 4 bits en mode global, la baisse sur images propres vaut 1,72 et 1,58 point
pour les graines 42 et 43, mais seulement 0,57 pour la 44. Par couche avec
bruit, la graine 43 perd 1,88 point. Les écarts ne sont pas monotones.
Sur la graine 42 bruitée, le mode global passe de 81,24 % à 81,33 %, puis
82,81 % et enfin 9,58 %. À 8 bits par couche, on observe aussi deux écarts
nuls, sur le propre en 43 et sur le bruité en 44.

Les trois entraînements partagent le même test et le même bruit. Une hausse
isolée ne prouve pas une amélioration générale. Un prochain essai indépendant
pourrait figer ces choix et utiliser de nouveaux tracés et de nouveaux masques,
sans régler le réseau sur les images déjà testées.

## 6. Le budget mémoire et les temps

Le réseau compte 78 400 + 1 000 poids et 100 + 10 biais. Les 894 valeurs
des tampons d’inférence occupent 3 576 octets en FP32. Les comptes suivants
sont **calculés** en octets, sans en-tête, alignement, pile, code ou système.

| Format | Matrices | Biais | Échelles | Total paramètres et échelles | Avec tampons |
|---|---:|---:|---:|---:|---:|
| FP32 | 317 600 | 440 | 0 | 318 040 | 321 616 |
| Tout en int8, hypothèse | 79 400 | 110 | 0 | 79 510 | 83 086 |
| 8 bits global / couche | 79 400 | 440 | 4 / 8 | 79 844 / 79 848 | 83 420 / 83 424 |
| 4 bits global / couche | 39 700 | 440 | 4 / 8 | 40 144 / 40 148 | 43 720 / 43 724 |
| 2 bits global / couche | 19 850 | 440 | 4 / 8 | 20 294 / 20 298 | 23 870 / 23 874 |

Les 264 Kio de SRAM hypothétiques du Pico correspondent à 270 336 octets.
Y copier tous les poids FP32 excède cette capacité. Les stocker en Flash
externe de 2 Mio (2 097 152 octets) et y lire les constantes laisse en SRAM
les tampons et les frais d’exécution. Les formats réduits supposent un
compactage et une reconstruction au fil de l’eau sur carte. Ici, les matrices
sont entièrement reconstruites sur CPU. Les fichiers FP32 font 318 060 octets,
dont 20 d’en-tête. Le détail du banc est dans [deployment](deployment/README.md).

**Conclusion.** Sur ces données, 8 bits restent sous le seuil de dégradation
dans chaque essai et permettraient de réduire le stockage des matrices par quatre.
Le banc ne montre pas de gain de temps systématique. Aucune mesure sur carte
ou de consommation électrique n’a été réalisée.
