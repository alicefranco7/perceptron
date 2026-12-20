# Calculs à expliquer

Les prévisions initiales se trouvent dans [previsions.md](previsions.md).
Ces calculs servent à les vérifier.

## Perceptron et Widrow–Hoff

Pour x = [1, 0], w = [0,2, −0,1], b = −0,5 et d = 1, le score vaut −0,3.

- Le perceptron décide 0, donc e = 1. Avec η = 0,01, le premier poids
  devient 0,21, le second reste à −0,1 et le biais devient −0,49.
- Widrow–Hoff utilise δ = −0,3 − 1 = −1,3. Le premier poids devient 0,213
  et le biais −0,487. La décision utilise le seuil 0,5. Même une décision
  correcte peut encore produire une correction tant que le score diffère de d.
- Pour le 0, η‖[x,1]‖² = 0,01 × (16 + 1) = 0,17. Pour le 1, on obtient
  0,01 × (9 + 1) = 0,10. Le biais multiplie l’entrée constante 1. Les
  deux quantités restent sous 2, ce qui vérifie la condition locale du sujet.

Avec deux classes équilibrées, répondre toujours 0 donne 50 % de réussite.
À 50 % de bruit le perceptron a 2 + 50 erreurs sur 100, soit 48 % de
réussite. Widrow–Hoff obtient 50 %. L’erreur de classification et la perte
quadratique L sont deux mesures différentes.

## Dix classes

Un chiffre 2 a pour cible [0,0,1,0,0,0,0,0,0,0]. Pour chacune des dix sorties,
on calcule d’abord le score, puis tous les écarts, puis les corrections.
Le plus grand score détermine la classe. L’ordre croissant des indices et
la comparaison stricte donnent le plus petit indice en cas d’égalité.
La matrice de confusion compte les lignes par classe réelle et les colonnes
par prédiction. Une réponse constante donnerait 50/500, soit 10 %.

## Réseau réduit 2 → 2 → 2

On part de [toy_case.json](../configs/toy_case.json) et de x = d = [1, 0].
Calculer σ(t) = 1/(1 + exp(−t)) à chaque couche.

1. u₀ = 0,2 × 1 − 0,1 × 0 + 0,1 = 0,3 et u₁ = −0,3 − 0,2 = −0,5.
   Les activations z valent 0,574443 et 0,377541.
2. v₀ = 0,5 z₀ − 0,6 z₁ + 0,05 = 0,110697 et
   v₁ = −0,7 z₀ + 0,8 z₁ − 0,05 = −0,150077.
   Les sorties s valent 0,527646 et 0,462551. Leur somme vaut environ
   0,990197. La décision est 0 et L = ½[(s₀−1)² + s₁²] = 0,218536.
3. Les erreurs de sortie (sᵢ−dᵢ)sᵢ(1−sᵢ) valent −0,117727 et +0,114989.
   En ramenant ces erreurs par W2 avant modification, on obtient
   δ₀ caché = z₀(1−z₀)(0,5 × (−0,117727) − 0,7 × 0,114989) ≈ −0,034067.
   Le second vaut +0,038218.
4. À η = 0,01, W1[0,0] devient 0,200341, W1[0,1] reste −0,1 car x₁ vaut 0.
   Le premier biais de sortie passe de 0,05 à 0,051177.
   Les douze gradients figurent dans [toy.json](../experiments/toy.json).

## Défaut volontaire du kit

La fonction fournie dans `tests/reference/debug_update.py` s’arrête deux
cases trop tôt. Les paramètres 10 et 11 sont les biais de sortie. L’effet
observé avant correction est nul sur ces deux cases, au lieu de −0,117727
et +0,114989 pour les gradients. Le test `test_numerical_gradient_and_debug`
reproduit les deux échecs et contrôle ensuite les 12 dérivées par différences
centrées avec h = 10⁻⁵. La correction de `src/toy.py` parcourt tous les
paramètres. Le test `test_paper_and_c` vérifie séparément la propagation et
la mise à jour C. Ces deux tests ont été ajoutés dans le commit 485a6d4.
