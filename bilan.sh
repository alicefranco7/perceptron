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
# Partir de la branche principale publiée, sinon de la copie locale.
base=origin/main
if ! git show-ref --verify --quiet "refs/remotes/$base"; then
    base=main
fi
file="fiches/bilan-$1.md"
# --no-track : un simple git push ne doit jamais viser main.
git switch --no-track -c "bilan/$1" "$base"
(set -o noclobber; cat fiches/bilan-modele.md > "$file")
echo "Fiche créée dans $file. Remplis ta prévision avant l’essai."
echo "Aucune identité modifiée, aucun commit et aucun envoi automatiques."
