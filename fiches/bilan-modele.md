# Bilan individuel

Ce bilan est personnel. Chacun l’écrit avec ses mots, sous son identité Git.
Un essai raté compte aussi, si on dit ce qu’on a essayé, observé et retenu.
Exemple rempli : [bilan-runze.md](bilan-runze.md).

- Nom et groupe à renseigner
- Travail que j’ai réalisé et référence Git ou trace vérifiable
- Aides utilisées et vérification que j’ai faite moi-même
- Fonction que je sais expliquer et figure correspondante
- Limite des résultats et prochain test indépendant
- Point que je ne comprends pas encore

## Ce qui est attendu de chacun

Un exemple précis pour chaque point, pas une case cochée.

- Une contribution précise : fichier, fonction, commit. Pour retrouver ses
  traces : `git log --all --format='%h %an %s' | grep -i mon-nom`.
- Une fonction que je sais expliquer, ligne par ligne.
- Un petit calcul refait à la main, puis comparé au programme.
- Un test que j’ai compris : ce qu’il vérifie et ce qu’il ne vérifie pas.
- Une correction que je peux justifier : avant, après, pourquoi.
- Une difficulté rencontrée ou un point que je ne comprends pas encore.

Idées d’essai, un seul changement à la fois : déplacer le seuil de décision
sur le 1, mesurer l’effet d’un pixel partagé entre deux motifs, provoquer
une égalité de scores à dix classes, comparer les deux biais du petit réseau
2 → 2 → 2. Les fichiers du manifeste (`src/motifs.py`, `src/mlp.c`, les CSV)
ne se modifient pas : écrire l’essai dans un test ou dans la fiche.

## Avant mon essai

Quel seul paramètre ou comportement vais-je modifier ? Que prévois-je et pourquoi ?
Enregistrer cette prévision avant de faire l’essai sur les motifs ou sur le petit réseau.

## Après mon essai

Commande, entrée, résultat attendu, résultat mesuré et explication de l’écart.

## Relecture croisée

Qui a relu quel test ? Quelle remarque et quelle suite ? À remplir après la relecture.
