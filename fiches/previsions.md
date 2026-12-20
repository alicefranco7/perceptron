# Prévisions avant les nouveaux essais

Ces prévisions assistées complètent la fiche de départ. Le dépôt contient
déjà le résultat de l’apprentissage du premier neurone.

1. Même après convergence, cinq inversions peuvent faire basculer le 1,
   proche du seuil. À 100 %, les 48 pixels changent et le motif est complémenté.
   Une réponse constante 0 réussirait 50 fois sur 100 sur le jeu équilibré.
2. À score 0,6 pour une cible 1, le perceptron ne change rien, Widrow–Hoff
   ajoute 0,004 aux poids actifs et au biais. Une petite perte signifie
   de petits écarts quadratiques moyens. Je prévois moins d’erreurs sur le 1
   à 10 % grâce à une marge accrue. Fixer l’ordre, les poids et les copies
   isole l’effet de la règle et du seuil.
3. Il faut 480 poids et 10 biais. En cas d’égalité on garde le premier maximum.
   Chaque ligne doit répartir 50 variantes d’un même chiffre entre les colonnes
   prédites. Les chiffres 8 et 9 pourraient se confondre. À 100 % aucune
   garantie. Une classe constante donnerait 10 % sur dix classes équilibrées.
4. Les gradients doivent tous décrire le même réseau avant correction.
   L’apprentissage modifie les poids, la validation choisit l’époque et le test
   estime ensuite la reconnaissance. Dix sigmoïdes indépendantes ne somment
   pas forcément à 1, on prend le maximum. Réussir avec les poids fournis
   vérifierait la lecture et la propagation sur quelques cas, sans valider
   la rétropropagation. On prévoit une baisse plus rapide de perte à 0,3.
