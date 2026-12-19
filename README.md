# Alerte précoce du sepsis en réanimation : XGBoost + SHAP (PhysioNet Challenge 2019)

Modèle qui estime, **heure par heure**, le risque qu'un patient de réanimation soit en train de développer un sepsis, à partir des seules mesures déjà disponibles à cette heure. Évalué sur des patients mis de côté **et sur un second système hospitalier jamais vu à l'entraînement**.

Ce projet n'utilise pas MIMIC-IV (accès soumis à une habilitation PhysioNet) : il utilise le jeu ouvert du **PhysioNet/Computing in Cardiology Challenge 2019**. Son étiquette est le sepsis selon Sepsis-3 tel que défini par le challenge, pas le choc septique.

## Données

- Source : PhysioNet/CinC Challenge 2019, jeux d'entraînement publics A (20 336 patients) et B (20 000 patients). D'après la description du challenge, ils viennent de deux systèmes hospitaliers différents (un troisième jeu reste caché). Licence **CC BY 4.0**.
- 40 variables par heure (signes vitaux, biologie, âge, sexe, service, délai d'admission, durée de séjour) et une étiquette `SepsisLabel` qui passe à 1 **six heures avant** l'apparition clinique du sepsis.
- Les données ne sont pas redistribuées ici : elles sont téléchargeables sur [physionet.org/content/challenge-2019](https://physionet.org/content/challenge-2019/1.0.0/) (miroir S3 `physionet-open`). 2 929 des 40 336 patients ont un sepsis.
- Référence du challenge : Reyna et al., *Early Prediction of Sepsis From Clinical Data*, Critical Care Medicine, 2020.

## Méthode

- 100 variables par heure construites **uniquement avec le passé** (donc calculables en temps réel) : dernière valeur connue, durée depuis la dernière mesure, moyenne/min/max sur 6 h et variation sur 6 h pour six signes vitaux, indice de choc, nombre de bilans, démographie. Voir `src/features.py`.
- XGBoost (arrêt précoce sur la précision-rappel de validation, 87 arbres retenus), `random_state` fixé.
- **Découpage par patient, jamais par heure** : hôpital A = 70 % entraînement / 10 % validation / 20 % test (14 235 / 2 033 / 4 068 patients). L'hôpital B (20 000 patients) sert de **test externe** et n'est jamais utilisé pour l'entraînement ni le choix des seuils.
- Intervalles de confiance à 95 % par rééchantillonnage de patients (100 tirages).

## Résultats

Niveau heure (toutes les heures de séjour) :

| Jeu de test | Heures | Prévalence horaire | AUROC (IC 95 %) | AUPRC (IC 95 %) |
|---|---|---|---|---|
| A, patients mis de côté | 158 239 | 2,26 % | 0,827 (0,812 à 0,840) | 0,108 (0,093 à 0,129) |
| **B, autre hôpital** | 761 995 | 1,41 % | **0,803** (0,794 à 0,814) | 0,070 (0,063 à 0,077) |

Niveau patient. Les seuils sont choisis sur la validation de A pour qu'environ 10, 20 ou 30 % des patients sans sepsis déclenchent une alerte. Un patient septique est « détecté » si la première alerte arrive au plus tard au début clinique du sepsis :

| Seuil visé | Hôpital | Patients sans sepsis alertés | Patients septiques détectés | Avance médiane (Q1 à Q3) |
|---|---|---|---|---|
| 10 % | A (test) | 8,8 % | 52,8 % | 34 h (12 à 72) |
| 10 % | B | 5,1 % | 42,1 % | 37 h (11 à 83) |
| 20 % | A (test) | 19,4 % | 67,8 % | 31 h (12 à 68) |
| 20 % | B | 12,1 % | 54,5 % | 33 h (8 à 80) |
| 30 % | A (test) | 29,0 % | 76,7 % | 34 h (12 à 72) |
| 30 % | B | 20,2 % | 62,8 % | 32 h (8 à 78) |

Courbes : `results/roc_pr.png`. Toutes les valeurs : `results/metrics.json`.

### Ce que le modèle utilise vraiment

Les variables les plus influentes (SHAP, `results/shap_top15.png`) sont surtout des **variables de processus de soin** : durée de séjour en réanimation, durée depuis la dernière mesure de FiO2, service, nombre de bilans réalisés. Elles reflètent en partie le fait que les soignants suspectent déjà un sepsis (on prescrit plus de bilans), pas seulement la physiologie du patient.

Pour mesurer cet effet, le même protocole a été relancé **sans** ces variables (61 variables restantes : valeurs cliniques et leurs tendances) :

| Version | AUROC A (test) | AUROC B (externe) | AUPRC B |
|---|---|---|---|
| Complète (100 variables) | 0,827 | 0,803 | 0,070 |
| Sans variables de processus de soin (61) | 0,773 | 0,754 | 0,054 |

Le modèle reste utile sans elles, avec les variables cliniques FiO2, lactate et urée en tête (`results_sans_processus/`), mais perd environ 0,05 d'AUROC. Le chiffre le plus honnête pour une physiologie « pure » est donc 0,75 en test externe.

## Limites

- **Ce n'est pas du choc septique ni MIMIC-IV.** L'étiquette est le Sepsis-3 du challenge (hausse de 2 points du SOFA et suspicion d'infection, définie par une hémoculture ou des antibiotiques IV), obtenue de façon rétrospective.
- **Précision faible** : la prévalence horaire est de 1 à 2 %, l'AUPRC de 0,07 à 0,11. À 20 % de patients sans sepsis alertés, il reste beaucoup de fausses alertes. Aucun usage clinique n'est revendiqué.
- **Avances longues à nuancer** : une avance médiane d'environ 30 h vient en partie d'alertes déclenchées très tôt dans le séjour (durée de séjour et mesures déjà dans les variables), pas d'un signal physiologique précoce.
- Pas de recalibration ni de score d'utilité officiel du challenge : mes métriques ne sont pas comparables au classement du challenge. Le jeu C caché n'est pas disponible.
- Pas de validation prospective. Un seul modèle et une seule graine ; les IC ne couvrent que le rééchantillonnage des patients du test.

## Reproduire

```bash
pip install -r requirements.txt
# télécharger les .psv de training_setA et training_setB dans data/A et data/B
python src/train_eval.py --data data --out results --boot 100
python src/train_eval.py --data data --out results_sans_processus --drop_process
```

Durée : environ 8 minutes de calcul plus le chargement des fichiers (environ 7 minutes) sur 2 cœurs CPU, sans GPU.

## Licence

Code : MIT. Données : CC BY 4.0, voir PhysioNet.
