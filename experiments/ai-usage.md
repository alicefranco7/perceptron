# Aide d’IA et vérifications

Le dépôt de départ mentionne Claude Opus 5.5 comme coauteur des commits
1800c73, 61bf0ab et 89b27a4 sur le neurone, la fiche et l’apprentissage.
L’étendue exacte des échanges antérieurs reste à confirmer par le groupe.

ChatGPT avec Codex a été sollicité pour terminer le TD. Son intervention
couvre les prévisions complémentaires, les étapes 1 à 4, les tests, le
banc, l’exécution sur machine hébergée, les graphiques et la rédaction.
Les motifs, la convention de bruit, le petit cas, les empreintes, les poids
de contrôle et le banc numérique proviennent du kit de Roland Cédric TAYO.
Les trois poids fournis sont uniquement des références pour les tests
de lecture et d’inférence. Les quatre apprentissages enregistrés ont été
réalisés pour ce projet.

## Exemple réel de sortie corrigée

Dans c643b57, le premier test proposé par l’IA imposait
`self.assertLessEqual(loss, .0001)` aux deux tailles de modèle.
Avec les dix motifs du kit, la graine 42 et η = 0,01, il échouait à
0,00011527098205312079. Le sujet permet aussi l’arrêt à 1 000 époques.
Le test confondait convergence de la perte et fin normale de la boucle.

Dans c6d02db, `MotifTests.test_models` contrôle l’atteinte du seuil en
binaire et, pour les dix classes, la limite de 1 000, la perte réellement
mesurée, l’absence d’arrêt plus tôt et les dix décisions correctes. La
règle d’apprentissage n’a pas changé. Pour reproduire la vérification,
lancer `python3 -m unittest tests.test_motifs.MotifTests.test_models -v`.

Le défaut volontaire du kit est un exercice distinct, traité dans
[les calculs](../fiches/calculs.md). Le premier entraînement C a aussi
révélé une collision avec le symbole système step. Le correctif a32990c
renomme la fonction et teste une époque contre un appel direct. Le commit
98f384b, au titre prématuré, ne contient que la trace du petit calcul.
Les quatre modèles entraînés sont dans b526008.

## Ce qui reste personnel

Chaque membre doit préciser son usage réel de l’IA, ses vérifications,
ce qu’il sait expliquer et ses doutes dans [son bilan](../fiches/bilan-modele.md).
Les contrôles automatiques ne valent pas relecture par un autre membre.
