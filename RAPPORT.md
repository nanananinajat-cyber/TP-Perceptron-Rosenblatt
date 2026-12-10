---
title: "TP1 — Le Perceptron de Frank Rosenblatt"
subtitle: "Compte-rendu : réponses et analyses"
author: "[Prénom NOM] — [Filière / Groupe]"
date: "Décembre 2026"
---

# 1. Introduction

Le perceptron, proposé par Frank Rosenblatt en 1958, est le premier modèle de neurone artificiel capable d'**apprendre** ses poids à partir d'exemples. Il réalise une classification binaire linéaire :

- score : z = w₀·x₀ + w₁·x₁ + … + wₙ·xₙ = wᵀx (avec x₀ = 1 pour le biais) ;
- prédiction : ŷ = +1 si z ≥ 0, sinon −1 ;
- règle d'apprentissage, appliquée uniquement si l'exemple i est mal classé : **w ← w + η · y⁽ⁱ⁾ · x⁽ⁱ⁾**.

Ce TP implémente le perceptron avec NumPy, étudie ses hyperparamètres, montre l'effet de la normalisation, illustre sa limite (XOR) et compare le résultat avec scikit-learn.

Tous les résultats ci-dessous sont reproductibles : les jeux de données sont générés avec des graines fixes (`seed = 7` et `seed = 42`).

# 2. Exercice 1 — Données et ajout du biais

Le jeu jouet contient 4 exemples à 3 caractéristiques. La fonction `add_bias` ajoute une colonne de 1 en tête de la matrice, ce qui donne `X_train_b` de forme **(4, 4)**. Le biais w₀ devient ainsi un poids comme les autres et la prédiction se réduit à un produit scalaire.

**Observation :** x₂ = 0 pour tous les exemples. Cette caractéristique ne porte aucune information ; on verra que son poids w₂ reste nul pendant tout l'apprentissage.

![Ajout de la colonne de biais](screenshots/01_ajout_biais.png)

# 3. Exercice 2 — Prédiction et métriques

## 3.1 Prédiction

Deux versions sont implémentées : une boucle explicite (`predict_one_example_loop`) et une version vectorisée (`predict`, basée sur `X_b @ w`). Elles donnent les mêmes résultats ; la version vectorisée est plus courte et bien plus rapide sur de grands jeux de données.

Vérification à la main pour le premier exemple avec w_init = [−2.4, −1.2, 0, 1.6] :
z = −2.4 − 1.2 + 0 + 1.6 × 4 = **2.8 ≥ 0** ⇒ ŷ = +1, ce qui est correct.

## 3.2 Métriques

| Poids | Erreurs | Accuracy | Coût de Rosenblatt |
|---|---|---|---|
| w_init = [−2.4, −1.2, 0, 1.6] | 0 | 1.00 | 0.0 |
| poids nuls | 2 | 0.50 | 0.0 |

**Analyse :**

- `w_init` sépare déjà parfaitement les données (scores z = [2.8, 1.6, −0.4, −4.0]).
- Avec des poids nuls, z = 0 pour tous les exemples et la convention signe(0) = +1 classe tout en +1 : les 2 exemples négatifs sont faux.
- Le **coût vaut pourtant 0** dans les deux cas : max(0, −y·0) = 0. Le critère de Rosenblatt ne pénalise pas les points situés exactement sur la frontière. Il faut donc toujours le compléter par le nombre d'erreurs.

![Calcul des métriques](screenshots/03_metriques.png)

# 4. Exercice 3 — Apprentissage

L'algorithme parcourt les exemples un par un et corrige les poids à chaque erreur. Il s'arrête quand une époque complète se termine sans erreur.

**Résultats (η = 0.2, poids initiaux nuls) :**

- convergence à l'**époque 15** ;
- poids finaux **w = [−1.2, −0.6, 0, 0.8]** ;
- prédictions = cibles, accuracy = 100 %.

**Analyse :**

- Le nombre d'erreurs ne décroît pas de façon régulière (1, 2, 2, 1, 2…) : corriger un exemple peut en dérégler un autre. C'est normal pour le perceptron, qui ne minimise pas une fonction de coût lisse.
- w₂ reste à 0 car x₂ = 0 : la correction η·y·x₂ est toujours nulle.
- La frontière obtenue, x₃ = (1.2 + 0.6·x₁) / 0.8, sépare bien les deux classes dans le plan (x₁, x₃). Il existe une infinité de frontières valides : le perceptron s'arrête sur la première trouvée, sans chercher à maximiser la marge (contrairement au SVM).

![Courbe d'erreurs et droite séparatrice](images/ex3_apprentissage.png)

# 5. Exercice 4 — Taux d'apprentissage et initialisation

Jeu 2D : 60 points issus de deux gaussiennes centrées en (3, 3) et (−1, −1), linéairement séparables.

| Expérience | η | Époques | Mises à jour | Accuracy |
|---|---|---|---|---|
| A : init nulle | 1.0 | 2 | 1 | 100 % |
| A : init nulle | 0.1 | 2 | 1 | 100 % |
| A : init nulle | 0.001 | 2 | 1 | 100 % |
| B : init [0.5, −0.5, 0.5] | 1.0 | 2 | 2 | 100 % |
| B : init [0.5, −0.5, 0.5] | 0.1 | 4 | 8 | 100 % |
| B : init [0.5, −0.5, 0.5] | 0.001 | 100 (max) | 541 | 96.67 % |

**Analyse :**

1. **Avec une initialisation nulle, η n'a aucun effet sur l'apprentissage.** Partant de w = 0, les poids valent toujours η × (somme des corrections y·x). Changer η multiplie simplement w par une constante positive, ce qui ne change pas le signe de wᵀx, donc ni les prédictions ni les erreurs. On le voit dans les poids finaux : [−1, 1.83, 1.06] pour η = 1 et [−0.1, 0.18, 0.11] pour η = 0.1.
2. **Avec une initialisation non nulle, η devient important**, car il fixe le poids des corrections par rapport à w_init. L'initialisation choisie est mauvaise (w₁ < 0 alors que la classe +1 a de grands x₁). Avec η = 1, deux corrections suffisent. Avec η = 0.001, chaque correction déplace à peine la frontière : après 541 corrections, l'algorithme n'a toujours pas convergé dans la limite de 100 époques.
3. Le théorème de convergence de Novikoff garantit que l'algorithme finira par converger, mais le nombre de mises à jour peut devenir très grand si η est petit devant la norme de w_init.

![Erreurs par époque selon η et l'initialisation](images/ex4_eta_init.png)

# 6. Exercice 5 — Normalisation des caractéristiques

Jeu « maisons » : surface ∈ [515, 2451] et nombre de chambres ∈ [1.1, 5.8]. Les échelles diffèrent d'un facteur ~500. Normalisation Z-score : x_norm = (x − μ) / σ, avec μ = [1539.6, 3.39] et σ = [562.5, 1.31].

| Données | Époques | Erreurs finales | Accuracy |
|---|---|---|---|
| Brutes | 5000 (max atteint) | 30 | 50 % |
| Normalisées | **4** | 0 | **100 %** |

**Analyse :**

- Chaque correction ajoute η·y·(1, surface, chambres). Sur les données brutes, la composante « surface » (~1000) écrase les deux autres : w₁ fait des sauts énormes alors que le biais w₀ et w₂ avancent par pas de 0.1 et ~0.3. La frontière oscille sans jamais se stabiliser : après 5000 époques, le modèle n'a pas convergé (w = [−2756, 50, 707]).
- Après normalisation, les caractéristiques sont centrées, de variance 1 et du même ordre que le biais. La convergence est atteinte en 4 époques.
- **Bonne pratique :** μ et σ sont calculés sur l'ensemble d'entraînement uniquement, puis réutilisés pour transformer les données de test, afin d'éviter toute fuite d'information.

![Convergence brutes vs normalisées](images/ex5_normalisation.png)

# 7. Exercice 6 — Portes logiques, XOR et MLP

## 7.1 AND, OR, XOR

| Porte | Linéairement séparable ? | Résultat |
|---|---|---|
| AND | oui | converge en 4 époques |
| OR | oui | converge en 4 époques |
| XOR | **non** | ne converge pas (4 erreurs par époque jusqu'à max_epochs = 50) |

Pour XOR, les points de la classe +1, (0,1) et (1,0), sont sur une diagonale et ceux de la classe −1, (0,0) et (1,1), sur l'autre. Aucune droite ne peut les séparer, donc le perceptron cycle indéfiniment. C'est la limite démontrée par Minsky et Papert (1969), qui a freiné la recherche sur les réseaux de neurones pendant plus d'une décennie.

![AND, OR et XOR](images/ex6_portes_logiques.png)

## 7.2 Solution 1 : caractéristique non linéaire

En ajoutant x₃ = x₁·x₂, le problème devient linéairement séparable dans l'espace (x₁, x₂, x₁x₂), puisque XOR(x₁, x₂) = x₁ + x₂ − 2·x₁x₂. Le perceptron converge en **8 époques** avec w = [−0.2, 0.2, 0.2, −0.6] et prédit correctement les 4 cas.

## 7.3 Solution 2 : perceptron multicouche

Réseau 2-2-1 avec activation échelon et poids fixés à la main :

- h₁ = H(x₁ + x₂ − 0.5) réalise OR ;
- h₂ = H(x₁ + x₂ − 1.5) réalise AND ;
- y = H(h₁ − h₂ − 0.5) réalise « OR et non AND », c'est-à-dire XOR.

Sorties obtenues : [0, 1, 1, 0], correctes. La couche cachée trace **deux** droites et la sortie les combine : la zone XOR = 1 est la bande entre elles. C'est le principe du Deep Learning : empiler des transformations simples pour obtenir des frontières complexes. En pratique, les poids sont appris par rétropropagation, ce qui exige des activations dérivables (sigmoïde, ReLU) au lieu de l'échelon.

![XOR résolu par un MLP](images/ex6_xor_mlp.png)

# 8. Exercice 7 — Comparaison avec scikit-learn

`StandardScaler` donne exactement la même normalisation que notre fonction (écart maximal = 0). Le `Perceptron` de scikit-learn (η₀ = 0.1) obtient :

| Implémentation | w₀ | w₁ | w₂ | Accuracy |
|---|---|---|---|---|
| Notre perceptron | 0.10 | 0.40 | 0.34 | 100 % |
| scikit-learn | 0.10 | 0.42 | 0.37 | 100 % |

Les directions normalisées de w sont quasi identiques ([0.19, 0.74, 0.64] contre [0.17, 0.74, 0.65]). Les petites différences viennent de l'ordre de parcours et des détails d'implémentation. scikit-learn apporte en plus : mélange des données à chaque époque (`shuffle`), régularisation (`penalty`), arrêt anticipé (`tol`, `early_stopping`), multi-classe (one-vs-rest) et un code optimisé.

# 9. Conclusion

- La règle de Rosenblatt est simple : on ne corrige les poids que sur les erreurs, et l'apprentissage s'arrête dès qu'une époque est parfaite.
- La convergence est garantie si et seulement si les données sont linéairement séparables.
- Le taux d'apprentissage n'a pas d'effet avec une initialisation nulle, mais en a un avec une initialisation quelconque.
- La normalisation est indispensable dès que les caractéristiques ont des échelles différentes (4 époques contre plus de 5000).
- Un perceptron seul ne trace qu'une frontière linéaire et ne peut pas résoudre XOR. Des caractéristiques non linéaires ou un réseau multicouche lèvent cette limite et ouvrent la voie aux réseaux de neurones modernes.

# Références

- F. Rosenblatt, « The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain », *Psychological Review*, 65(6), 1958.
- A. B. J. Novikoff, « On Convergence Proofs for Perceptrons », *Symposium on the Mathematical Theory of Automata*, 1962.
- M. Minsky, S. Papert, *Perceptrons*, MIT Press, 1969.
- Documentation scikit-learn : `sklearn.linear_model.Perceptron`.
