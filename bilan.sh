#!/usr/bin/env bash
# Chaque personne travaille avec sa propre configuration Git.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# != 1 || ! "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "Usage : bash bilan.sh mon-pseudo" >&2
    exit 2
fi
if [[ -n "$(git status --porcelain)" ]]; then
    echo "Termine les changements en cours avant de créer ta branche." >&2
    exit 1
fi
base=td/perceptron-mnist
if ! git show-ref --verify --quiet "refs/heads/$base"; then
    base=origin/td/perceptron-mnist
fi
file="fiches/bilan-$1.md"
git switch -c "bilan/$1" "$base"
(set -o noclobber; cat fiches/bilan-modele.md > "$file")
echo "Fiche créée dans $file. Remplis ta prévision avant l’essai."
echo "Aucune identité modifiée, aucun commit et aucun envoi automatiques."
