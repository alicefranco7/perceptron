# Hypothèse préalable du 20 décembre 2026

Dépôt alicefranco7/perceptron, base 89b27a4. Cette prévision est proposée avec
l’aide de ChatGPT. Le premier commit contenant cette fiche fixe les choix
avant les mesures. On peut le retrouver avec
`git log --diff-filter=A -- experiments/hypothesis.md`.

**Prévision.** En descendant de 32 à 8, 4 puis 2 bits, la première chute
d’au moins un point devrait se produire à 4 bits en mode global et à 2 bits
par couche. Un maximum commun peut imposer un pas trop grand à une matrice
de faible amplitude. Avec trois niveaux, beaucoup de petits poids risquent
de disparaître dans les deux modes. Une seule combinaison graine et condition
dont le premier seuil diffère suffit à réfuter cette prévision générale.

**Choix gelés.** Premier essai à 0,01 (42) pour suivre train et validation
uniquement. Campagne à 0,3 (42, 43, 44), cinq époques, 5 000 exemples,
1 000 en validation, minimum de perte de validation. Les 10 000 images test
restent réservées à la campagne, une référence FP32 par graine et six
variantes reconstruites en FP32, biais intacts. Comparaison séparée sur
images propres et sur les mêmes copies à 78 inversions (graine 2026).
Mesurer aussi l’inférence sur CPU pour la graine 42, les six variantes
face au FP32 sur entrées propres. Voir `configs/protocol.json`.
