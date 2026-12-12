# Macro Risk Regime Monitor (MRRM)

[English](README.md) · Français

Page locale qui suit le stress du marché. Elle télécharge quelques séries Yahoo, en fait un indice du jour, puis range la période en Risk-On, Neutre ou Stress.


La page se lance en local. La date de départ se règle dans la barre latérale, 2007 par défaut. Cette barre règle aussi la longueur des fenêtres, le nombre de régimes et la méthode. Les cours restent en cache six heures. Le bouton Clear cache relance le téléchargement.

En haut, le régime en cours et le niveau de l'indice. Dessous : la courbe, les facteurs en z-score, les poids du jour, une heatmap, le S&P 500 coloré par régime, et un tableau de dates de crise connues (2008, 2011, 2015, 2018, 2020, 2022, 2024). Un bouton exporte le CSV. Quand une série optionnelle ne se met plus à jour, elle sort des nouvelles fenêtres d’ACP, sans effacer son historique. Un avertissement le signale. S&P 500 et VIX sont obligatoires.

Les cours viennent de Yahoo Finance, prix ajustés.

| Nom | Ticker | Lecture |
|-----|--------|---------|
| VIX | `^VIX` | volatilité implicite, en niveau |
| Credit | HYG / IEF | moins le log du ratio. Le high yield qui se dégrade fait monter le facteur |
| Curve | `^TNX` et `^IRX` | l'opposé de la pente 10 ans moins 3 mois. Une courbe plate ou inversée fait monter le facteur |
| RVol | `^GSPC` | volatilité réalisée du S&P 500, log-rendements des séances imprimées, fenêtre glissante, annualisée |

L'indice monte quand le stress monte. Chaque facteur est d'abord comparé aux séances d'avant : la moyenne et l'écart-type s'arrêtent à la veille, pour qu'un choc du jour ne fabrique pas sa propre norme. Ces z-scores sont résumés par le premier axe d'une ACP calculée seulement sur les séances passées (504 par défaut, proche des 500 séances utilisées par l'OFR). Le poids du VIX est gardé positif. Zéro, c'est la norme récente. Au-dessus, le stress dépasse cette norme.

Le régime préféré est un HMM à deux ou trois états (Kritzman, Page et Turkington, 2012). Si l'ajustement échoue, la page passe à un GMM, puis à des quantiles. Un régime déjà terminé et trop court est absorbé par le précédent. Celui qui est encore en cours reste affiché, même s'il vient de commencer. Le HMM et le GMM sont estimés sur tout l'échantillon chargé : ces étiquettes peuvent changer quand l'historique s'allonge. Les quantiles coupent avec les séances connues ce jour-là, jour inclus. Une séance du S&P 500 sans cours sort du calcul de la volatilité. Les valeurs déjà calculées de l'indice ne bougent pas.

L'OFR publie son indice à partir de 33 séries. Ici il y en a quatre. L'idée reprise est la même : un niveau qui monte avec le stress, des poids estimés sur le passé, et aucune séance future dans le calcul du jour.

## Lancer

```bash
uv venv .venv
uv pip install -r requirements.txt -r requirements-dev.txt --python .venv/bin/python
.venv/bin/streamlit run mrrm.py
```

La page écoute en local. Les tests :

```bash
.venv/bin/pytest
```

La campagne, les techniques et le dernier passage sont dans [tests/README.md](tests/README.md).

## Fichiers

| Fichier | Rôle |
|---------|------|
| `mrrm.py` | la page Streamlit |
| `mrrm_core.py` | téléchargement, indice, régimes |
| `mrrm_plots.py` | graphiques |
| `tests/` | suite et campagne |

