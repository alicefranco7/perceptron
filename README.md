# Du perceptron à MNIST

TD INEM de CY Tech. Les quatre étapes, la quantification et le banc CPU
ont été exécutés. **92,34 à 92,48 % sur les 10 000 images propres** avec
les trois modèles FP32 entraînés.

Groupe Rata : Alice Franco, Axel Cottrant, Thiruluxan Jeyakumar et Runze Yuan.
Le bilan de Runze est déposé. Les bilans d’Alice, d’Axel et de Thiruluxan et
la relecture croisée des tests restent à faire.

[Rapport et figures](RAPPORT.md) · [Calculs](fiches/calculs.md) ·
[Hypothèse préalable](experiments/hypothesis.md) · [Usage de l’IA](experiments/ai-usage.md) ·
[Mesures CPU](deployment/README.md) · [Sujet](perceptron.pdf) ·
[Bilan de Runze](fiches/bilan-runze.md)

![Exemples réels et décisions en FP32](figures/examples.png)

## Vérifier hors ligne

Linux ou WSL sur processeur little-endian, Python ≥ 3.10, GCC et Make.
Sur Ubuntu, les paquets utiles sont git, build-essential, python3 et
python3-matplotlib. Depuis la racine du dépôt, lancer les commandes suivantes.

```bash
make verify
python3 -m src.toy
```

La première compile le C, lance 48 tests dont les 90 sorties de contrôle,
puis vérifie l’intégrité et la cohérence des résultats archivés. Le message « Limite de
1000 époques atteinte » est le résultat attendu à dix classes. Aucune
bibliothèque matricielle ou d’IA n’intervient dans les calculs.

## Reproduire les mesures

Avec Matplotlib pour les figures et un accès à Internet au premier lancement,
`make all` régénère les résultats et le manifeste dans le dossier courant.
Pour préserver les données archivées, utiliser une copie de travail séparée.

```bash
git worktree add --detach ../perceptron-reproduction HEAD
cd ../perceptron-reproduction
make all
```

| Commande | Effet |
|---|---|
| `make motifs` | Étapes 1 à 3, mêmes copies que le kit, poids et CSV, petit calcul |
| `make data` | Téléchargement CVDF si nécessaire, validation des en-têtes et SHA-256 |
| `make train` | Pilote et trois entraînements, rechargement et comparaison bit à bit |
| `make research` | Test final des poids gelés sur 21 combinaisons et deux conditions |
| `make bench` | 3 campagnes × 10 paires × 6 variantes sur CPU |
| `make figures` | Six figures à partir des CSV et des images locales |
| `make verify` | Tests et contrôle des archives sans refaire la campagne |
| `make clean` | Supprime `build/` et les caches Python, jamais les mesures |

Les données décompressées se placent dans `data/mnist/` et restent hors Git.
Le téléchargement vérifie les quatre SHA-256 avant toute utilisation.
Les mesures archivées ont été produites sous Python 3.12. La CI relance
`make verify` sous Python 3.10, 3.12 et 3.13, et la commande passe aussi sous
macOS arm64. Les temps et les arrondis peuvent varier selon l’hôte. Le rapport décrit l’exécution d’origine. Ne pas utiliser
les scores de test pour régler de nouveaux paramètres.

## Lire les preuves

- [Configurations](configs/protocol.json) et [manifeste](experiments/manifest.json).
  La graine initialise les poids puis le mélange des exemples. Le pas 0,3
  est le dernier candidat du protocole fourni. Le manifeste désigne le
  commit du code en place au moment des mesures. Les fichiers compilés
  sont reconstruits localement. Leur empreinte dépend du compilateur.
- [Comparaison binaire](experiments/comparison.csv), [dix scores](experiments/clean.csv),
  [confusion](experiments/confusion.csv), [apprentissages](experiments/mnist.csv),
  [choix par validation](experiments/selected.csv), [test](experiments/quantization.csv)
  et [pertes en points](experiments/drops.csv). Une perte négative correspond à un gain.
- `artifacts/` contient les modèles appris. `tests/reference/` contient uniquement
  les contrôles du kit. Les fichiers INEMMLP1 contiennent un en-tête de 20 octets
  et W1, b1, W2, b2 par lignes en float32 little-endian.
- L’hypothèse a été enregistrée localement dans 7828295 avant les mesures.
  Jalons Git locaux fournis avec le projet `day1-data`, `day1-core`,
  `day1-trained`, `day1-quantization`, `day1-submission`.
  Ce dernier repère la livraison technique, avant les bilans personnels.

## Avant la remise

Chaque personne peut démarrer sa propre fiche avec `bash bilan.sh mon-pseudo`
sur une copie propre et à jour (`git fetch`). Le script crée une branche à
partir de `main` et un modèle de bilan. Le [bilan de Runze](fiches/bilan-runze.md)
montre une fiche remplie.
Vérifier son identité avec `git var GIT_AUTHOR_IDENT`, rédiger une prévision,
la commiter, puis faire et expliquer son propre essai. Chaque membre peut par exemple
déplacer le seuil sur le 1, mesurer l’effet d’un pixel partagé, provoquer
une égalité de scores ou comparer les deux biais du petit réseau.
Faire relire un test par un autre membre. Compléter le nom du groupe et
la déclaration d’IA avec vos vérifications réelles. La personne qui administre
le dépôt doit vérifier l’invitation de `rolln7drktayau`. Contrôler la CI
après publication et relire la branche avant de la fusionner.

## Sources

[Kit étudiant de Roland Cédric TAYO](https://rolln7drktayau.github.io/courses/embedded-ai/day1/student-materials.zip),
[métadonnées et fichiers MNIST CVDF](https://github.com/cvdfoundation/mnist),
[règle de chaîne CS231n](https://cs231n.github.io/optimization-2/),
[fiche Pico](https://www.raspberrypi.com/products/raspberry-pi-pico/).
Le générateur du kit a été reproduit et comparé octet par octet pour les motifs
et les images de test. Les références du kit servent exclusivement aux contrôles.
