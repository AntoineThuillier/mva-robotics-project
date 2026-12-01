# Figure vitesse / vitesse cible et sévérité de D

## La figure

`outputs/heading/heading_speed.png` (série 6) et `outputs/heading/run_series_speed.png` (Run, séries
6 et 7). Une politique finale, 64 épisodes de 20 s (`validation/speed_vs_target.py`) :

- chaque épisode reçoit un v* fixe, de 1 à 5 m/s ; direction et v* gelés pendant l'épisode ;
- vitesse = vitesse du centre de masse projetée sur la direction cible, moyennée de 2 s à la fin
  (ou à la chute) ;
- un point = un épisode (v*, vitesse moyenne). Diagonale = suivi parfait.

Aucune récompense n'est calculée : c'est une mesure physique, en ligne droite et en régime établi.

## Plancher et plafond

- **Plafond** (Walk, ≈ 1,1 m/s) : pas d'allure rapide dans les données, la politique ne va pas plus
  vite.
- **Plancher** (Run) : segment horizontal à gauche, au-dessus de la diagonale. La politique refuse
  d'aller plus lentement, car il faudrait quitter l'allure « course ».

Dans les deux cas, le style l'emporte sur la tâche. Le plancher se place là où ralentir encore
coûterait plus en r_S que ça ne rapporte en r_G : **plus D est sévère, plus le plancher est haut.**

| Run | Vitesse atteinte à v* = 1 m/s | Allure |
|---|---|---|
| Série 6 (D : 8 mises à jour / itération) | 0,85 m/s, pas de plancher | piétinement, pas de 0,19 m |
| Série 7 (D : 32) | 1,50 m/s, plancher jusqu'à v* ≈ 1,8 | cadence de course, pas de 0,46 m |
| Article (Fig. 4, lu à l'œil) | ≈ 2,8 m/s, plancher jusqu'à v* ≈ 3 | |

Le task return ne voit presque pas le plancher (0,86 en série 6, 0,84 en série 7) : r_G est plat près
de la cible (voir `task-return-diff-explained.md`).

## Pourquoi le plancher de l'article est plus haut

Vitesse de la racine dans les 47 clips Run, pondérée comme D les échantillonne :

| | 10ᵉ centile | Médiane | Vitesse la plus fréquente | Sous 1,5 m/s |
|---|---|---|---|---|
| Toutes les images | 1,60 | 2,51 | 2,62 | 8 % |
| Régime établi (accélération < 1 m/s²) | 2,05 | 2,60 | 2,62 | 6 % |

Les deux planchers tombent sur deux points de cette distribution :

- **article, ≈ 2,8 m/s** : la course **typique** des clips ;
- **série 7, ≈ 1,5 m/s** : le **bas** de la distribution (démarrages et arrêts, ≈ 8 % des images).

Hypothèse : AMP aligne la **distribution** des transitions de l'agent sur celle de la mocap.

- **D faible** (série 6) : accepte même des transitions absentes des données, d'où le piétinement.
- **D moyen** (série 7) : accepte les transitions qui **existent** dans les données, même rares. La
  politique va lentement en imitant les démarrages en permanence.
- **D fort** (article) : repère que l'agent **surreprésente** ces transitions rares. La politique
  revient à la course typique.

Notre D est moins sévère que celui de l'article parce que, pour compenser nos itérations 32 fois plus
grosses, on a multiplié le pas de la politique par 12,5, mais pas celui de D.

## À confirmer

- Coïncidence de valeurs, pas une preuve. La série 8 (pas de D × 12,5) est le test : son plancher
  devrait monter au-dessus de 1,5 m/s.
- Une seule graine par série ; plancher de l'article lu à l'œil ; protocole de l'article non décrit.
- Autres différences possibles : simulateur (Newton 240 Hz contre Bullet 1,2 kHz), personnage,
  version des clips.
