# Pourquoi notre AMP Run a le même task return que Locomotion

| Task return (normalisé) | Article (Table 1) | Nous (séries 6 et 7) |
|---|---|---|
| Locomotion | 0,90 | 0,86 |
| Run | **0,63** | **0,86** |

Dans l'article, Run est bien en dessous de Locomotion. Chez nous, ils sont au même niveau.

## Ce que mesure le task return

À chaque pas, r_G = exp(−0,25 (v* − v)²), où v est la vitesse du centre de masse projetée sur la
direction cible. Le task return est la somme des r_G sur un épisode de 20 s (600 pas), divisée par
600. La politique optimise 0,5 × r_G + 0,5 × r_S : l'écart entre le task return et 1 mesure en
grande partie **ce qu'elle concède à la tâche pour respecter le style** (le reste : chutes,
transitions).

- Article : Run concède beaucoup. Il refuse d'aller sous ≈ 2,8 m/s (Fig. 4), et perd sans doute
  aussi dans les virages et les changements de vitesse.
- Nous : Run ne concède pas plus que Locomotion.

Les données Run sont a priori les mêmes (47 clips, 204,4 s). La différence vient donc de **la
sévérité du discriminateur D**, pas des données.

## Le mécanisme

À v* = 1 m/s, avec des données de course, la politique a deux options :

- **A, courir** (style des données), mais trop vite : r_G baisse, r_S reste correct ;
- **B, piétiner** à la bonne vitesse : r_G = 1, r_S baisse si D repère que ce n'est pas de la course.

Exemple pour illustrer (les valeurs de r_S ne sont pas mesurées) :

| | r_G | r_S, D peu sévère | r_S, D sévère |
|---|---|---|---|
| A : courir à 2,8 m/s | 0,44 | 0,45 | 0,45 |
| B : piétiner à 1 m/s | 1,00 | 0,40 | 0,05 |
| Total A (0,5 r_G + 0,5 r_S) | | 0,45 | 0,45 |
| Total B | | **0,70** | 0,53 |

Avec un D peu sévère, B gagne largement. Plus D est sévère, plus l'écart se resserre, jusqu'à ce que
la course gagne : c'est le plancher de vitesse de l'article.

Être sévère, ce n'est pas seulement reconnaître l'agent (nos D le reconnaissent à 99 %), c'est
**noter nettement plus bas un mouvement très éloigné de la mocap qu'un mouvement proche**.

## Ce qu'on a mesuré

| | Série 6 (D : 8 mises à jour / itération) | Série 7 (32) |
|---|---|---|
| Sortie moyenne de D, mocap (cible +1) | 0,48 | 0,67 |
| Sortie moyenne de D, agent (cible −1) | −0,54 | −0,69 |
| Allure à v* = 1 m/s | piétinement, pas de 0,19 m | cadence de course, pas de 0,46 m |
| Vitesse à v* = 1 m/s | 0,85 m/s | 1,50 m/s |
| Task return | 0,86 | 0,84 |

En série 7, D sépare davantage la mocap de l'agent, et la politique abandonne le piétinement : un
plancher apparaît à ≈ 1,5 m/s (`outputs/heading/run_series_speed.png`).

Le task return ne bouge pas, parce que r_G est très plat près de la cible : aller à 1,5 m/s quand on
demande 1 m/s donne encore r_G = 0,94, et ne concerne que v* ∈ [1, 1,5], soit 12,5 % des cibles.
Même un plancher à 2,8 m/s ne ferait perdre qu'environ 10 % (task return ≈ 0,78). Le reste de
l'écart avec le 0,63 de l'article vient d'ailleurs (virages, changements de vitesse, chutes ou
protocole d'évaluation, non mesurés). **Le task return voit mal les petites concessions : il faut
regarder la vitesse et l'allure.**

## Pourquoi notre D est moins sévère que celui de l'article

1. **Il apprend moins vite que la politique.** Nos itérations sont 32 fois plus grosses (131 072
   échantillons contre 4096). Pour compenser, on a multiplié le pas de la politique par 12,5
   (4e-6 → 5e-5), mais pas celui de D (1e-5) : la politique exploite les failles de D plus vite que
   D ne les corrige.
2. **Il fait moins de pas de gradient par échantillon** : environ 16 à 64 fois moins que l'article,
   en supposant que l'article fait une passe sur les nouvelles données à chaque itération (il ne le
   précise pas).
3. **Sa normalisation sur agent + mocap**, ajoutée pour le problème du cou, réduit sa sensibilité aux
   petits écarts sur toutes ses entrées.

La série 8 teste le point 1 : la série 6 avec le pas de D multiplié par 12,5, comme celui de la
politique.

## Limites

- Une seule graine par série.
- Les valeurs de r_S du tableau illustratif ne sont pas mesurées.
- La courbe Run de l'article est lue à l'œil sur la Fig. 4.
