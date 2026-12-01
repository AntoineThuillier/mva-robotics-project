# Limites

## 1. AMP dépend de la propreté de la mocap

Le discriminateur D exploite le moindre défaut de la mocap. Dans les 47 clips Run, le cou vaut
exactement 0 (rotation et vitesse) sur toutes les frames. Comme l'entrée de D était normalisée sur la
mocap seule, l'écart-type de ces 18 entrées était au plancher : un mouvement du cou de 1 à 2° chez
l'agent donnait ±10 en entrée de D. D avait donc un indice parfait et impossible à effacer, et la
récompense de style s'effondrait (r_S ≈ 0,05). D'autres défauts du même type existent : des NaN sur
le cou de `humanoid_walk.pkl`, et des pieds 2 à 3 cm sous le sol qui faisaient sauter le personnage.

Ce n'est pas du reward hacking au sens strict (l'agent qui exploite la récompense), mais l'inverse :
**D prend un raccourci** sur un artefact des données, au lieu de juger le style. Nous l'avons corrigé
en normalisant l'entrée de D sur l'agent et la mocap, comme MimicKit, mais l'article ne décrit pas cette
normalisation. Un utilisateur doit vérifier sa mocap à la main.

## 2. Le style limite la tâche aux allures présentes dans la mocap

Les clips Walk vont d'environ 0,6 à 1,5 m/s, alors que v* est tiré dans [1, 5] m/s. La politique Walk
plafonne à environ 1,1 m/s quelle que soit la cible, et son retour de tâche monte puis redescend
(pic à 0,60 vers 1e8 échantillons, 0,43 à la fin) : quand D s'améliore, elle échange le suivi de v* contre une marche plus naturelle.
Run et Locomotion, dont les clips vont jusqu'à environ 4,9 m/s, suivent v*.

**Est-ce un problème ?** Pas pour la méthode : si on donne de la marche, on veut que le personnage
marche, et c'est la preuve que la contrainte de style fonctionne. C'en est un pour l'utilisateur :

- il faut une mocap qui couvre toutes les vitesses que la tâche demande ;
- le compromis entre tâche et style est réglé par les poids w_G et w_S, fixés à la main (0,5 et 0,5),
  et rien n'empêche la politique de sacrifier la tâche ;
- le retour de tâche seul ne permet pas de comparer des jeux de données différents : le Walk est
  pénalisé par une évaluation conçue pour des vitesses qu'il ne contient pas.

## 3. Autres limites

- **Budget de calcul.** 300 M d'échantillons par politique. Avec le pas de la politique de l'article
  (4e-6), aucune tâche n'apprend dans ce budget : nous utilisons celui de MimicKit (5e-5).
- **Écarts de simulation.** Newton (solveur MuJoCo) à 240 Hz au lieu de Bullet à 1,2 kHz, et un
  personnage de MimicKit : les chiffres ne sont pas directement comparables à ceux de l'article.
- **Pas de mesure chiffrée du style.** La qualité du mouvement est jugée sur les vidéos et par r_S,
  qui dépend de D et n'est pas comparable d'un run à l'autre.
