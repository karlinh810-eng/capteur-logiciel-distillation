# Capteur logiciel pour une colonne de distillation

Projet tutoré d'IA appliquée – Licence 3 Génie des Procédés – Projet P2.

## Objectif
Estimer en continu la composition d'un produit de colonne de distillation à partir de mesures faciles (températures, pression, débits), malgré le bruit, la dérive et le décalage temporel des données.

## Contenu du dépôt
- `app.py` : tableau de bord (Streamlit) du capteur logiciel, avec alertes, panne de capteur, repli et ré-estimation.
- `requirements.txt` : bibliothèques nécessaires.
- `01_donnees_debutanizer.ipynb` : préparation et analyse des données.
- `02_modelisation_capteur_logiciel.ipynb` : PLS, Random Forest, MLP, LSTM et comparaison à la référence.
- `03_robustesse_derive_alerte.ipynb` : bruit, pannes, dérive et alerte de qualité.

## Données
Jeu de référence Debutanizer Column (2394 échantillons).

## Lancer le tableau de bord
pip install -r requirements.txt
python -m streamlit run app.py

## Hypothèses de travail
Le retard de l'analyseur et la limite de qualité sont des hypothèses, à confirmer avec l'encadrant.

## Équipe
Groupe 2 : à compléter (noms des membres) – Encadrant : à compléter.
