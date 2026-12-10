# 🧠 TP1 — Le Perceptron de Frank Rosenblatt

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243?logo=numpy)
![scikit-learn](https://img.shields.io/badge/scikit--learn-comparaison-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

Implémentation **from scratch** (NumPy) du perceptron de Rosenblatt (1958) : prédiction, règle d'apprentissage, étude du taux d'apprentissage, normalisation, limite du XOR, perceptron multicouche et comparaison avec scikit-learn.

`#MachineLearning` `#DeepLearning` `#Perceptron` `#Python` `#DataScience` `#NeuralNetworks` `#NumPy` `#ScikitLearn`

---

## 📌 Sommaire
- [Contenu du dépôt](#-contenu-du-dépôt)
- [Installation et exécution](#-installation-et-exécution)
- [Rappel théorique](#-rappel-théorique)
- [Exercices et résultats](#-exercices-et-résultats)
- [Captures d'écran](#-captures-décran)
- [Conclusion](#-conclusion)
- [Auteur](#-auteur)

## 📁 Contenu du dépôt

```
.
├── TP1_Perceptron_Rosenblatt.ipynb   # Notebook complet, commenté et exécuté
├── RAPPORT.md                        # Compte-rendu : réponses et analyses (version GitHub)
├── RAPPORT.pdf                       # Compte-rendu au format PDF
├── images/                           # Figures générées par le notebook
├── screenshots/                      # Captures d'écran des cellules exécutées
├── requirements.txt                  # Dépendances Python
└── README.md
```

## ⚙️ Installation et exécution

```bash
git clone https://github.com/<votre-utilisateur>/TP1-Perceptron-Rosenblatt.git
cd TP1-Perceptron-Rosenblatt
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook TP1_Perceptron_Rosenblatt.ipynb
```

Les jeux de données sont générés avec des graines fixes : les résultats sont reproductibles.

## 📐 Rappel théorique

| Élément | Formule |
|---|---|
| Score | `z = wᵀx = w₀ + w₁x₁ + … + wₙxₙ` (avec `x₀ = 1`) |
| Prédiction | `ŷ = +1 si z ≥ 0, sinon −1` |
| Mise à jour (si erreur) | `w ← w + η · y · x` |
| Critère de Rosenblatt | `J(w) = Σ max(0, −y·z)` |

**Théorème de Novikoff :** si les données sont linéairement séparables, l'algorithme converge en un nombre fini de mises à jour.

## 🧪 Exercices et résultats

| # | Thème | Résultat clé |
|---|---|---|
| 1 | Données et biais | Colonne `x₀ = 1` ajoutée → `X_train_b` de forme (4, 4) |
| 2 | Prédiction et métriques | Versions boucle et vectorisée ; `w_init` donne 0 erreur |
| 3 | Apprentissage | Convergence à l'**époque 15**, `w = [−1.2, −0.6, 0, 0.8]` |
| 4 | η et initialisation | Init nulle : η sans effet. Init non nulle : η = 0.001 ne converge pas en 100 époques |
| 5 | Normalisation Z-score | **4 époques** (normalisé) contre plus de 5000 sans convergence (brut) |
| 6 | Portes logiques / XOR | AND, OR : OK. XOR : impossible, résolu via `x₁·x₂` ou un MLP 2-2-1 |
| 7 | scikit-learn | Même accuracy (100 %) et direction de `w` quasi identique |

<p align="center">
  <img src="images/ex3_apprentissage.png" width="85%"><br>
  <em>Exercice 3 : évolution des erreurs et droite séparatrice</em>
</p>

<p align="center">
  <img src="images/ex5_normalisation.png" width="85%"><br>
  <em>Exercice 5 : effet de la normalisation sur la convergence</em>
</p>

<p align="center">
  <img src="images/ex6_portes_logiques.png" width="85%"><br>
  <em>Exercice 6 : AND et OR sont séparables, XOR ne l'est pas</em>
</p>

<p align="center">
  <img src="images/ex6_xor_mlp.png" width="45%"><br>
  <em>Exercice 6 : XOR résolu par un perceptron multicouche</em>
</p>

L'analyse détaillée de chaque exercice se trouve dans le [compte-rendu](RAPPORT.md).

## 📸 Captures d'écran

Les captures des cellules exécutées (code + sorties) se trouvent dans [`screenshots/`](screenshots/) :

| Capture | Contenu |
|---|---|
| `01_ajout_biais.png` | Ajout de la colonne de biais |
| `02_prediction_vectorisee.png` | Prédiction vectorisée |
| `03_metriques.png` | Erreurs, accuracy, coût |
| `04_entrainement_ex3.png` / `05_courbes_ex3.png` | Apprentissage et visualisation |
| `06_eta_initialisation.png` / `07_courbes_eta.png` | Expériences sur η et l'initialisation |
| `08_normalisation.png` / `09_courbes_normalisation.png` | Brut vs normalisé |
| `10_portes_logiques.png` → `12_xor_mlp.png` | AND / OR / XOR, `x₁·x₂`, MLP |
| `13_sklearn.png` / `14_comparaison_sklearn.png` | Comparaison avec scikit-learn |

## ✅ Conclusion

Le perceptron est un classifieur linéaire simple dont la convergence est garantie sur des données séparables. Il est sensible à l'échelle des caractéristiques (d'où la normalisation) et ne peut pas résoudre des problèmes non linéaires comme XOR. Empiler plusieurs neurones (MLP) lève cette limite : c'est le point de départ du Deep Learning.

## 👤 Auteur

**[Prénom NOM]** — [Filière / Établissement]  
📧 [email] · 💼 [LinkedIn]

---
*Topics GitHub suggérés : `machine-learning` `deep-learning` `perceptron` `python` `data-science` `neural-networks` `numpy` `scikit-learn` `jupyter-notebook`*
# TP-Perceptron-Rosenblatt
