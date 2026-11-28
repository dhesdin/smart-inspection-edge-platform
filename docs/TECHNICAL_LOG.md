# Journal de bord - Smart Inspection Edge Platform

## Date : conception initiale, choix méthodologiques et bootstrap technique

_Début juillet_

### 1. Contexte

Démarrage du projet Smart Inspection Edge Platform : passage du cadrage théorique (dataset, méthodes, architecture) à l'initialisation technique complète du repo.

### 2. Ce qui a été fait concrètement

Choix et téléchargement du dataset MVTec AD (source officielle, licence CC BY-NC-SA vérifiée)

Choix des méthodes : PaDiM et STFPM, toutes deux from scratch, benchmarkées l'une contre l'autre

Conception de l'architecture src/smart_inspection/ : data/, models/ / sous-packages padim - stfpm, training/, evaluation/, api/, config/, io/

Séparation des fichiers de configuration : configs/common.yaml, configs/padim.yaml, configs/stfpm.yaml

Bootstrap complet du repo : git init, remote SSH, README.md, .gitignore, LICENSE (MIT)

Écriture de pyproject.toml (dépendances, groupes dev/edge(phase2), config ruff/pytest, src-layout)

Écriture du Makefile (setup, test, lint, clean)

Installation et vérification de l'environnement sur deux machines : laptop (PyTorch CPU) et PC fixe (PyTorch 2.13.0, RTX 3070 Ti, CUDA 13.2 confirmés fonctionnels)

Structure outputs/ (models, figures, reports, logs) avec .gitkeep

### 3. Difficultés rencontrées et comment elles ont été résolues

#### Rôle des masques ground_truth/ pour les images good/ du test set

**Problème :** je pensais qu'il fallait "superposer" les masques et entraîner le modèle dessus.

**Fausse hypothèse :** je mélangeais phase d'entraînement et phase d'évaluation.

**Insight :** les masques ne sont utilisés qu'après coup, uniquement pour calculer une métrique (comparaison heatmap générée vs masque réel), jamais vus par le modèle. Pour les images good/ (qui n'ont pas de masque physique sur le disque), il faut générer un masque vide en code, seulement pour l'évaluation.

#### Erreur de syntaxe Makefile (ifeq et tuple Python)

**Problème 1 :** if eq (...) au lieu de ifeq (...) - syntaxe Make invalide.

**Problème 2 :** sys.version_info < (3.10) - (3.10) n'est pas un tuple sans virgule, donc la comparaison ne fonctionnait pas comme prévu.

**Résolution :** ifeq en un mot, et (3,10) avec virgule pour créer un vrai tuple.

#### NVML library version mismatch sur le PC fixe

**Problème :** nvidia-smi échouait après installation des dépendances CUDA via pip.

**Résolution :** reboot machine -> fonctionne.

### 4. Décisions d'architecture / conception, avec le raisonnement

Strategy Pattern pour models/ (classe abstraite AnomalyMethod + factory.py) plutôt que des if/else dispersés : permet à training/ et au futur api/ d'appeler method.fit()/method.predict() sans jamais besoin de connaître l'implémentation sous-jacente (STFPM - PaDiM).

api/ comme sous-package dans src/ plutôt qu'à la racine du repo : un seul artefact installable (pip install .) + Docker en un seul bloc.

Trois fichiers YAML (common.yaml + padim.yaml + stfpm.yaml) plutôt qu'un seul fichier avec sections : permet de charger uniquement la sous-config pertinente selon la méthode entraînée.

PaDiM ET STFPM from scratch, plutôt qu'utiliser Anomalib pour l'une des deux : décision prise après avoir chiffré le coût en temps : j'ai jugé que l'apprentissage des statistiques multivariées (mean/covariance, Mahalanobis) est transférable au-delà de ce seul projet, contrairement à l'usage d'une librairie toute faite.

Contraintes de version souples avec borne haute (torch>=2.13,<3.0) dans pyproject.toml, plutôt que versions figées : flexibilité sur les correctifs mineurs, protection contre une rupture de version majeure non testée. Un lock file séparé (à générer via pip freeze) reste la source de vérité pour la reproductibilité stricte.

PyTorch installé différemment selon la machine (CPU sur laptop, CUDA 13.2 sur PC fixe) sans que pyproject.toml ne distingue les deux : le choix de variante matérielle se fait à l'installation, documenté dans le README, pas dans le fichier de dépendances du projet.

### 5. Ce que j'ai appris

J'ai dû sortir du réflexe classification supervisée que j'avais avec CIFAR-10 pour comprendre qu'en anomaly detection one-class, il n'y a structurellement aucun label pendant l'entraînement - soit on fait de la reconstruction, soit de la distillation teacher/student, mais jamais de cross-entropy classique sur une seule classe.

J'ai appris à séparer clairement ce qui sert à l'entraînement de ce qui sert uniquement à l'évaluation - typiquement les masques de ground truth ne sont jamais vus par le modèle, ils servent seulement à calculer une métrique après coup.

Sur l'architecture, j'ai choisi un Strategy Pattern pour pouvoir comparer deux méthodes (une avec gradient, une sans) derrière une interface commune, sans dupliquer la logique d'orchestration entre l'entraînement et la future API d'inférence.

---

# Journal de bord - Smart Inspection Edge Platform

## Date : session SIP#1

### 1. Contexte

Écriture des trois fichiers de configuration YAML (common.yaml, padim.yaml, stfpm.yaml) et du module config/loader.py chargé de les localiser, charger et fusionner. Objectif secondaire : comprendre en profondeur les mécanismes CNN (convolution, feature maps,..) nécessaires pour justifier les choix de configuration de PaDiM/STFPM.

### 2. Ce qui a été fait concrètement

3 fichiers YAML finalisés dans configs/ : common.yaml (backbone, layers, seed, cudnn_deterministic, device, input_size, chemins data/paths), padim.yaml (configuration spécifique à PaDiM), stfpm.yaml (configuration spécifique à STFPM).

config/loader.py complet, 5 fonctions :

get_root_dir() : ancrage repo via remontée des parents jusqu'à pyproject.toml

\_get_config_path() (privée) : résout root_dir/configs/<fichier>

read_yaml() : charge un YAML avec gestion d'erreurs (FileNotFoundError, yaml.YAMLError)

resolve_config_paths() : charge common.yaml et résout les sections data/paths en objets Path absolus, laisse params intact

merge_yaml() : fusionne config commune + config spécifique, priorité au spécifique

Script scripts/00_debug_loader.py validant l'ensemble de bout en bout.

Squelette vide de data/dataset.py (AnomalyDataset avec 4 méthodes en pass/TODO).

Lint/format appliqués : ruff check et ruff format passent sans erreur sur loader.py.

### 3. Difficultés rencontrées et comment elles ont été résolues

#### Duplication de résolution de chemin dans read_yaml/get_paths

**Problème :** get_paths appelait get_config_path puis passait un chemin déjà résolu à read_yaml, qui elle-même rappelait get_config_path en interne -

**Résolution :** identification que read_yaml gère déjà seule toute la résolution, donc get_paths/resolve_config_paths doit lui passer le nom de fichier brut, sans jamais appeler get_config_path elle-même.

#### Incompréhension du mécanisme feature maps / canaux / champ récepteur (CNN)

**Problème :** Difficulté centrale de la session : confusion initiale entre "canal" et "filtre", entre l'évolution de la résolution spatiale (diminue en profondeur) et celle du champ récepteur (augmente en profondeur) - perçus à tort comme contradictoires.

**Résolution :** obtenue après plusieurs itérations d'illustrations (calcul de convolution avec vrais chiffres, comparaison visuelle layer1 vs layer3 sur une même rayure) : compris que layer1 (haute résolution, champ récepteur étroit) détecte bien les petits défauts locaux tandis que layer3 (basse résolution, champ récepteur large) les "noie" statistiquement, d'où la nécessité de combiner plusieurs couches pour PaDiM/STFPM plutôt que d'en choisir une seule.

### 4. Décisions d'architecture / conception, avec le raisonnement

n_features absent de stfpm.yaml : PaDiM a besoin de réduire la dimensionnalité avant de calculer une matrice de covariance (coût de calcul/stockage) ; STFPM ne calcule jamais de covariance, sa loss est une distance directe entre features, donc ce paramètre n'a pas de sens pour cette méthode.

freeze_backbone exclu du YAML, fixé en dur dans le code : le gel du teacher dans STFPM n'est pas un hyperparamètre ajustable mais une contrainte structurelle de la méthode.

Masque de zéros plutôt que None pour les images sans défaut : simplifie le code d'évaluation : consommateur (mais négligeable) et évite des vérifications conditionnelles répétitives

Split train/val sera géré par l'orchestrateur d'entraînement, pas par AnomalyDataset : le Dataset doit rester agnostique de la méthode consommatrice - c'est un composant de plus haut niveau qui compose les objets, pas au Dataset de connaître PaDiM ou STFPM.

Fonction _get_config_path marquée privée (préfixe _) : détail d'implémentation interne à loader.py.

Priorité de merge : config spécifique > config commune en cas de conflit de clé, implémentée via l'ordre d'écriture dans {**common, **model}. Le plus spécifique prioritaire sur le plus général.

### 5. Ce que j'ai appris

Sur les CNN, j'ai compris que "plus de canaux" et "moins de résolution spatiale" ne sont pas deux effets contradictoires mais deux mesures indépendantes qui évoluent chacune dans un sens différent, c'est un réel compromis

---

# Journal de bord - Smart Inspection Edge Platform

## Date : début Aout (session CI + AnomalyDataset, en deux temps avec une pause entre les deux)

### 1. Contexte / objectif du jour

Mise en place de la CI GitHub Actions minimale (lint only), puis implémentation complète de AnomalyDataset : (images + masques de segmentation), méthode par méthode avec test isolé à chaque étape.

### 2. Ce qui a été fait concrètement

CI GitHub Actions (.github/workflows/ci.yml) :

Triggers push + pull_request sur main

Steps : actions/checkout@v4 -> actions/setup-python@v4 (3.12) -> pip install -e .[dev] -> ruff check . + ruff format --check .

Pas de job pytest (tests/ vide)

Pas de branch protection (décision explicite, solo workflow)

AnomalyDataset (src/smart_inspection/data/dataset.py), classe complète :

\***\*init\*\***(category, split) : résolution des chemins via resolve_config_paths("common.yaml"), validation d'existence category_path puis split_path, garde-fou ValueError si dataset vide, construction de deux pipelines Compose distincts (transform_image avec Normalize ImageNet, transform_mask sans)

\_discover_samples(split_path) : scan pathlib.iterdir() + is_dir(), label 0 (good) / 1 (defect), construction du chemin masque par correspondance de nom (stem + "\_mask" + suffix) sous ground_truth/<sous-catégorie>/

\***\*len\*\*** : trivial

\***\*getitem\*\***(idx) : chargement PIL à la demande, transform image (Resize/ToTensor/Normalize ImageNet) et masque (Resize/ToTensor seul), tensor de zéros (1, H, W) si pas de masque réel

Tests empiriques : comptage validé par glob manuel indépendant (83/83 sur bottle/test), shapes confirmées (3,256,256)/(1,256,256), masque de zéros vérifié, plage de valeurs image cohérente avec normalisation ImageNet.

### 3. Difficultés rencontrées et comment elles ont été résolues

#### Confusion CI : environnement local vs runner GitHub

**Problème :** je pensais que la machine CI avait "tout ce qu'il faut" comme ma machine locale, donc je ne comprenais pas pourquoi il fallait un step de récupération du code.

**Fausse hypothèse :** assimiler le runner GitHub Actions à mon PC local, alors que c'est une VM vierge et éphémère, détruite après chaque run.

**Résolution :** une fois la distinction posée clairement (VM neuve à chaque fois, rien n'y persiste), j'ai reconstruit moi-même la nécessité d'un step actions/checkout avant tout le reste.

#### Confusion pathlib : navigation entre dossiers frères (test/ -> ground_truth/)

**Problème :** je n'arrivais pas à comprendre comment construire dynamiquement le chemin vers ground_truth/<sous-catégorie>/ à partir d'un sous-dossier de test/, en particulier je pensais que p.name allait "se recalculer" en fonction d'où on en était dans la construction du chemin final.

**Fausse hypothèse :** croire que p.name était une valeur dynamique réévaluée à chaque ligne, plutôt qu'une valeur figée dès l'entrée dans le tour de boucle.

**Résolution :** traçage pas à pas avec des vraies valeurs (p = .../bottle/test/broken_large/, donc p.name = "broken_large", fixe pour tout le tour) - j'ai compris que je récupère juste une string (le nom) à un endroit, que je réutilise ensuite dans une construction de chemin totalement indépendante (split_path.parent / "ground_truth" / p.name / mask_filename). Le mécanisme ne marche que parce que MVTec garantit les mêmes noms de sous-dossiers entre test/ et ground_truth/ - sinon ça pointerait vers un chemin inexistant sans erreur immédiate (construire un Path ne vérifie jamais son existence réelle).

#### Normalisation recalculée sur MVTec au lieu des stats ImageNet fixes

**Problème :** j'ai voulu calculer mean/std sur mes propres images pour la normalisation.

**Fausse hypothèse :** j'avais oublié que le backbone ResNet est pré-entraîné sur ImageNet, donc attend des données normalisées avec les stats ImageNet, pas des stats recalculées sur mon dataset.

**Résolution :** rappel du principe (le backbone a appris avec une distribution de pixels précise, changer cette distribution en entrée casse le bénéfice du pré-entraînement) - utilisation des constantes IMAGENET_MEAN/STD.

### 4. Décisions d'architecture / conception, avec le raisonnement

CI vibe-coder plutôt qu'à la main : ROI pédagogique trop faible sur ce type de tâche.

Validation d'existence category_path avant split_path dans \***\*init\*\*** : ordre choisi selon la hiérarchie réelle des chemins.

Masque de zéros plutôt que None pour les images normales : décision actée en amont, implémentée ici - simplifie le code (pas de branchement conditionnel à chaque usage).

Deux pipelines Compose séparés (transform_image avec Normalize, transform_mask sans) plutôt qu'un seul pipeline partagé : la normalisation ImageNet n'a de sens que pour des valeurs de couleur RGB, pas pour une carte binaire qui sert à indiquer les zones anormales.

Boucle for explicite plutôt que list comprehension pour \_discover_samples : préférée pour la lisibilité et la facilité de debug étape par étape, vu la complexité de la logique imbriquée (label + condition + calcul de chemin masque).

### 5. Ce que j'ai appris

J'ai compris très concrètement pourquoi une CI tourne sur une machine complètement différente de la mienne - une VM neuve à chaque run, sans aucun état persistant - et pourquoi ça impose une étape explicite de récupération du code avant de pouvoir faire quoi que ce soit dessus.

Sur la normalisation ImageNet, j'ai bien intégré que ce n'est pas une convention arbitraire : le backbone pré-entraîné a appris sur une distribution de pixels précise, et si je recalcule mes propres stats ou que je m'arrête à ToTensor() sans Normalize, je casse silencieusement l'hypothèse sur laquelle repose tout le transfer learning - sans qu'aucune erreur ne se déclenche pour me le signaler.

---

# Journal de bord - Smart Inspection Edge Platform

## Date : sessions milieu août 2026

### 1. Contexte

Conception de l'interface commune `AnomalyMethod` avec le Strategy Pattern et de `factory.py`, puis implémentation complète de PaDiM (`__init__`, `fit()`, `predict()`), de la configuration jusqu'au calcul final du score d'anomalie.

Objectif secondaire : valider empiriquement chaque étape du pipeline PaDiM sur la catégorie `bottle` de MVTec AD, plutôt que de considérer l'implémentation comme correcte uniquement parce qu'elle s'exécute sans erreur.

### 2. Ce qui a été fait concrètement

`models/base.py` :

- Classe abstraite `AnomalyMethod(ABC)`.
- Définition de l'interface commune avec deux méthodes abstraites :
  - `fit(train_loader: DataLoader) -> None`
  - `predict(image: Tensor) -> tuple[float, Tensor]`

`models/factory.py` :

- Dictionnaire statique `METHODS` associant les noms de méthodes à leurs classes :
  - `"padim"` -> `PaDiM`
  - `"stfpm"` -> `STFPM`
- Fonction `create_method(method_name) -> AnomalyMethod`.
- Gestion explicite d'une méthode inconnue avec `ValueError`.

`models/padim/model.py` - implémentation complète de PaDiM :

- `__init__` :
  - chargement de `common.yaml` et `padim.yaml` ;
  - merge de la configuration commune et spécifique ;
  - fixation de la reproductibilité avec `torch.manual_seed` et `cudnn.deterministic` ;
  - chargement du ResNet18 pré-entraîné ;
  - gel de l'ensemble des paramètres du backbone ;
  - passage en mode `.eval()` permanent ;
  - résolution dynamique du device ;
  - installation de forward hooks sur `layer1`, `layer2` et `layer3` ;
  - utilisation d'un pattern `make_hook(layer_name)` avec closure pour conserver le nom de chaque couche.

- `fit()` :
  - extraction des features par batch sous `torch.no_grad()` ;
  - récupération des sorties des trois couches via les hooks ;
  - upsampling de `layer2` et `layer3` vers la résolution spatiale de `layer1` avec `F.interpolate` ;
  - concaténation des trois couches sur la dimension des canaux ;
  - restructuration des features avec `permute` puis `reshape` afin d'obtenir une représentation `(H*W, N, C)` ;
  - réduction dimensionnelle aléatoire et reproductible de 448 à 100 canaux avec `torch.randperm` ;
  - conservation des mêmes indices pour la phase de prédiction ;
  - calcul vectorisé de la moyenne pour chaque position spatiale ;
  - calcul vectorisé de la covariance par position ;
  - utilisation de la correction de Bessel avec division par `N-1` ;
  - régularisation des matrices de covariance avec `+ epsilon * I`.

- `predict()` :
  - extraction des features d'une seule image avec exactement le même pipeline que pendant `fit()` ;
  - upsampling et concaténation des trois couches ;
  - application des mêmes indices de réduction dimensionnelle utilisés pendant l'entraînement ;
  - calcul vectorisé de la distance de Mahalanobis pour chaque position spatiale ;
  - calcul de la carte d'anomalie ;
  - score global obtenu avec le maximum de la carte ;
  - retour du score et de la carte d'anomalie.

Scripts de debug :

- `02_debug_padim.py` utilisé pour vérifier séparément :
  - le device utilisé ;
  - le gel des paramètres du backbone ;
  - le mode `eval()` ;
  - le fonctionnement des hooks ;
  - les shapes obtenues pendant `fit()` ;
  - puis le comportement discriminant complet entre une image `defect` et une image `good`.

Validation empirique :

- test réalisé sur la catégorie `bottle` de MVTec AD ;
- vérification du pipeline jusqu'au score final ;
- comparaison d'une image `defect` avec une image `good` pour vérifier que le modèle produit bien un signal d'anomalie cohérent.

### 3. Difficultés rencontrées et comment elles ont été résolues

#### Sur-ingénierie de `factory.py` avant l'existence des méthodes concrètes

**Problème :** je voulais déjà construire la factory avec des imports vers `PaDiM` et `STFPM`, alors que les classes n'étaient pas encore réellement implémentées.

**Cause :** volonté d'avancer simultanément sur plusieurs blocs au lieu de suivre une progression où chaque composant est testable avant de construire le suivant.

**Résolution :** reconnaissance qu'un fichier dépendant de classes inexistantes ne peut pas être validé correctement. La factory a donc été finalisée après avoir disposé d'au moins une implémentation concrète.

#### Pic mémoire critique pendant `fit()`

**Problème :** le premier lancement de `fit()` a fait chuter la RAM disponible jusqu'à environ 187 Mio sur une machine disposant de 15 Go, provoquant le crash de VSCode. Aucun swap n'était configuré.

**Première intuition erronée :** je pensais principalement au volume des features concaténées à 448 canaux.

**Diagnostic :** la réduction `n_features=100` arrivait effectivement après la construction complète du tensor à 448 canaux. Elle ne supprimait donc pas le pic mémoire principal.

La cause déterminante était surtout l'absence de `torch.no_grad()` autour des forwards : PyTorch construisait inutilement un graphe de calcul alors qu'aucun gradient n'est utilisé dans PaDiM.

**Résolution :** ajout de `torch.no_grad()` autour de la boucle d'extraction des features.

**Validation :** surveillance simultanée de la mémoire avec `free -h -s 1`, permettant de constater empiriquement un pic nettement plus faible, avec environ 6,8 Gio disponibles après correction.

#### Distance de Mahalanobis : ordre des multiplications matricielles

**Problème :** premiers essais avec des variables `centered_line` et `centered_column` dont les noms ne correspondaient pas réellement aux shapes, entraînant une confusion sur l'ordre des `torch.matmul`.

**Cause :** difficulté à visualiser les multiplications matricielles batchées avec des vecteurs considérés successivement comme lignes et colonnes.

**Résolution :** retour à un exemple manuel avec deux canaux et calcul complet jusqu'à un scalaire égal à `10`.

Cela a permis de reconstruire la formule :

`(x - μ)ᵀ Σ⁻¹ (x - μ)`

avant de la traduire en opérations PyTorch vectorisées.

#### Confusion `torch.Size` vs `Tensor`

**Problème :** tentative d'appeler `.shape` sur un objet obtenu par `.shape[2:]`.

**Cause :** supposition que tout objet manipulé dans le pipeline était nécessairement un tensor.

**Résolution :** clarification de la distinction :

- un `Tensor` contient les données ;
- `.shape` renvoie une description de ses dimensions ;
- `.shape[2:]` renvoie un objet `torch.Size`, qui décrit déjà des dimensions et n'est pas lui-même un tensor.

### 4. Décisions d'architecture / conception, avec le raisonnement

`predict()` prend une seule image et jamais un `DataLoader` : le score d'une image de test est indépendant des autres images. À l'inverse, `fit()` doit disposer de l'ensemble des images normales d'entraînement pour estimer correctement les moyennes et covariances. Cette séparation correspond également au futur endpoint FastAPI `/predict`, qui recevra une image par requête.

`factory.py` reste une fonction simple plutôt qu'une classe : aucune donnée d'état ne doit être conservée entre deux appels.

Dictionnaire `METHODS` plutôt qu'une chaîne de `if/elif` : l'ajout d'une future méthode, (Ex : PatchCore), nécessite uniquement l'ajout d'une entrée dans le dictionnaire au lieu de modifier une logique conditionnelle existante.

Score global obtenu avec `max()` plutôt qu'avec la moyenne de la carte d'anomalie : un défaut industriel peut être extrêmement localisé. Une éraflure sur quelques pixels serait diluée par une moyenne sur l'ensemble des 4096 positions spatiales, alors que le maximum conserve directement le signal de la position la plus anormale.

Réduction des canaux uniquement après concaténation des trois couches : réduire séparément `layer1`, `layer2` et `layer3` imposerait artificiellement une répartition des 100 features entre les couches. La sélection aléatoire appliquée après concaténation permet au contraire de sélectionner librement parmi les 448 canaux issus des trois niveaux du backbone.

`+ epsilon * I` conservé après la division par `N-1` : choix volontaire de respecter l'ordre de la formule méthodologique de PaDiM plutôt que de déplacer arbitrairement la régularisation dans le calcul de covariance.

Correction de Bessel avec `N-1` systématiquement : reste celui correspondant à la convention statistique standard pour un échantillon.

### 5. Ce que j'ai appris

J'ai surtout compris que la mémoire PyTorch ne dépend pas uniquement de la taille des tensors que je vois explicitement dans mon code. Le framework peut construire implicitement un graphe de calcul complet pendant les forwards. Dans un algorithme comme PaDiM, où aucun gradient n'est nécessaire, `torch.no_grad()` est donc une condition importante de bon fonctionnement et pas une simple optimisation. Dans mon cas, son ajout a transformé un pipeline qui faisait crasher l'IDE en un pipeline exploitable.

Pour les calculs matriciels comme la covariance ou la distance de Mahalanobis, j'ai adopté une nouvelle méthode de travail : avant d'écrire une vectorisation PyTorch complexe, je vérifie les shapes et l'ordre des opérations avec un petit exemple numérique calculé à la main. Cela permet de comprendre réellement ce que fait la vectorisation au lieu de simplement reproduire une formule ou du code trouvé ailleurs.

---

# Journal de bord - Smart Inspection Edge Platform

## Date : fin août 2026 (plusieurs sessions)

### 1. Contexte

Finalisation du chantier `factory.py`/PaDiM entamé la veille (`03_debug_factory.py`, refactor de PaDiM en fonctions pures testables, tests mathématiques Bessel/régularisation/Mahalanobis), puis implémentation complète de STFPM depuis zéro : compréhension du papier, `__init__` (teacher/student), `fit()` (vraie boucle de gradient), `predict()`.

### 2. Ce qui a été fait concrètement

**Factory / PaDiM - clôture du chantier de la veille :**

- `scripts/debug/03_debug_factory.py` : script d'intégration `create_method("padim") -> fit() -> predict()`, avec recherche d'une image bad/good par label (pas d'index en dur), assertion explicite `score_bad > score_good`.
- Refactor de PaDiM : extraction de `_compute_covariance`, `_regularize_covariance`, `_compute_mahalanobis_distance` en `@staticmethod` pures (aucune dépendance à `self`), permettant de les tester sans charger le ResNet18.
- `tests/test_padim.py` : 3 tests mathématiques avec valeurs calculées à la main - correction de Bessel (vecteur `[1,2,3]`, variance attendue = 1), régularisation `+εI` avec inverse d'une matrice 2×2 calculé à la main, Mahalanobis avec Σ=identité (réduction à une distance euclidienne au carré).
- Vérification croisée CPU (machine1) vs GPU (machine2) : ratio bad/good passe de ~8x (CUDA) à ~2.1x (CPU) sur le même code - confirmé comme un effet de non-reproductibilité de `torch.randperm` entre devices, pas une régression.

**STFPM - implémentation complète :**

- Lecture du papier STFPM (arXiv:2103.04257), sections 3.2/3.3, reconstruction de la compréhension conceptuelle (teacher gelé, student appris uniquement sur images normales).
- `__init__` : deux ResNet18 séparés (teacher `weights="DEFAULT"`, student `weights=None`), `requires_grad` opposé, hooks doubles via `make_hook(features_dict, layer_name)` généralisée pour écrire dans deux dictionnaires séparés (`self.teacher_features`/`self.student_features`) sans collision.
- 3 méthodes mathématiques `@staticmethod` testées isolément : `_normalize_features` (wrapper `F.normalize`), `_compute_distillation_loss` (Eq.1, `0.5 * sum((F_t-F_s)²)`), `_compute_spatial_mean_loss` (Eq.2, `mean(dim=(2,3))`).
- `fit()` : ABC `AnomalyMethod.fit()` modifiée pour accepter `val_loader: DataLoader | None = None` (rétrocompatible avec PaDiM). Boucle epoch complète (train avec `backward()`/`step()`, eval sous `no_grad()`), checkpoint sur meilleure val loss via `copy.deepcopy(state_dict())`, guard rails (`ValueError` si `val_loader` manquant ou aucun best model trouvé).
- `predict()` : forward teacher/student sur une image, upsampling de chaque anomaly map par couche vers la taille de l'image originale (pas vers `layer1` comme PaDiM), combinaison par produit élément-wise, score = `max()`.
- `tests/test_stfpm.py` : 6 tests (normalize x3, distillation loss x2, spatial mean x1).
- Validation empirique complète sur `bottle`, 100 epochs réelles (hyperparams du papier) : train loss 1.66 -> 0.088, val loss 1.95 -> 0.094, score final bad=0.0858 vs good=0.0035 (ratio ~24x).

### 3. Difficultés rencontrées et comment elles ont été résolues

#### Vectorisation vs boucle Python - pourquoi PyTorch n'a pas besoin de boucle explicite

**Problème :** je pensais qu'il fallait boucler explicitement sur chaque position spatiale `(i,j)` pour appliquer la normalisation, comme le suggérait la notation indicielle du papier.

**Résolution :** Compréhension de ce que fait PyTorch "sous le capot" - une boucle existe bien, mais écrite en C++/CUDA compilée, exécutée en parallèle massif sur GPU, pas en Python interprété.

#### `state_dict()` par référence vs `copy.deepcopy`

**Problème :** je ne savais pas comment faire un snapshot des poids du student à un epoch donné pour les restaurer plus tard.

**Résolution :** compris que state_dict() seul retourne des références vers les tensors vivants du modèle, pas un snapshot indépendant - utilisation de copy.deepcopy(state_dict()) pour obtenir une vraie copie figée.

### 4. Décisions d'architecture / conception, avec le raisonnement

Signature de l'ABC `AnomalyMethod.fit()` étendue avec `val_loader: DataLoader | None = None` plutôt que deux méthodes distinctes ou un `fit()` qui fait le split lui-même : le split 80/20 est une responsabilité de construction des données (futur `training/`), pas de la méthode ML elle-même - PaDiM n'en a jamais eu besoin, STFPM en a besoin structurellement à cause du gradient. Python ne vérifie que le nom des méthodes abstraites, pas leur signature complète, donc PaDiM reste valide sans modification.

Deux dictionnaires séparés (`self.teacher_features`/`self.student_features`) plutôt qu'un seul dictionnaire avec des clés préfixées : (`self.teacher_features["layer1"]` se lit sans ambiguïté) et évite un risque de collision d'écriture entre les deux forwards.

Optimizer recréé à chaque appel de `fit()` plutôt que stocké dans `__init__` : repartir sans état de momentum résiduel d'un éventuel entraînement précédent sur la même instance.

Le score scalaire final ne sert qu'à la classification image-level, la localisation reste disponible dans la carte complète avant `.max()`.

Produit element-wise et somme pondérée entre couches (Eq. 3) volontairement **non extraits** en méthodes testables séparées : logique triviale (3 lignes, pas de risque mathématique caché), même raisonnement déjà appliqué à `mean()` seul sur PaDiM

### 5. Ce que j'ai appris

Sur le plan technique, j'ai consolidé ma compréhension de la distillation de connaissance (knowledge distillation) au-delà du cas de STFPM : un student qui n'apprend que sur des données normales n'a statistiquement aucune raison de bien généraliser sur des patterns jamais vus, ce qui est le principe fondateur de toute la détection d'anomalie par distillation - mais j'ai aussi identifié moi-même une limite réelle à cette hypothèse (un student qui généraliserait "trop bien" pourrait produire un faux négatif), ce qui m'a permis de comprendre que c'est un pari empirique validé par les résultats du papier, pas une garantie mathématique absolue.

---

# Journal de bord - Smart Inspection Edge Platform

## Date : début septembre 2026 (training/ + evaluation/)

### Contexte

`training/train.py` (orchestrateur générique) + `evaluation/evaluate.py` (AUROC sur test set complet). Remplace le ratio bad/good à 2 échantillons par une métrique statistiquement valide, comparable entre PaDiM et STFPM.

### Réalisations

- Property abstraite `validation_split_ratio` (`float | None`) sur `AnomalyMethod` : PaDiM --> `None`, STFPM --> son ratio config. Permet à `train()` de rester générique.
- `train()` : split conditionnel (`random_split`), `drop_last=False` forcé sur val_loader, guard clauses (ratio hors (0,1), split vide, loader vide), un seul `Generator(seed)` partagé entre split et shuffle du train_loader (y compris sans split, cas PaDiM) --> reproductibilité complète.
- `batch_size` sorti des yaml spécifiques --> `common.yaml` seul, argument obligatoire de `train()` : paramètre d'exécution générique, pas structurel (contrairement à `validation_split_ratio`) --> pas ajouté à `AnomalyMethod`.
- `evaluate()` : dé-batch image par image pour `predict()`, guard clauses (loader vide / classe unique)
- Validé empiriquement : `06_debug_training.py` (86% poids student changés, état interne PaDiM non nul), `07_debug_evaluate.py` (AUROC STFPM 0.996 / PaDiM 0.993, 10 epochs, run de validation pipeline - pas le run définitif).

### Difficultés

- J'avais supprimé par erreur la garde "classe unique" dans `evaluate.py`.
- **AUROC non proche de 0.5** : le premier signale une inversion de convention (label/score), le second une vraie absence de discrimination. `1 - 0.15 = 0.85` : diagnostic à corriger, pas modèle à réentraîner.

### Décisions clés

- `validation_split_ratio` en property abstraite plutôt que `isinstance`/YAML rouvert dans `train()`
- `batch_size` diffère de `validation_split_ratio` : exécution générique vs structurel méthode --> deux traitements différents.

### Appris

AUROC bas = deux diagnostics distincts selon qu'il est proche de 0 ou de 0.5. Arbitrage contrat abstrait vs paramètre d'orchestrateur : dépend de la nature structurelle ou non du paramètre.

_Suite : script de comparaison PaDiM/STFPM (run définitif 100 epochs) + benchmark FPS/RAM. Dette vus aussi : boilerplate config dupliqué (les yaml) (scripts debug : 03/05/06/07), couplage evaluate.py aux labels {0,1}._

---

# Journal de bord - Smart Inspection Edge Platform

## Date : fin septembre 2026 (audit complet + correction critique PaDiM)

### Contexte
Finalisation du benchmark FPS/VRAM entre PaDiM et STFPM, config des scripts debug refactorée et correction critique de PaDiM.
Audit externe en lecture seule sur l'ensemble du repo par Claude (Opus) (code, tests, CI, historique git). Révèle un bug de fond dans la comparaison PaDiM/STFPM qui invalide les résultats FPS/VRAM produits jusqu'ici.

### Réalisations
- **Bug critique corrigé** : `predict()` de PaDiM recalculait `torch.linalg.inv(cov)` (4096 inversions de matrices 100×100) à chaque appel, alors que `cov` est fixe après `fit()`. Précalcul de `self.inv_cov` une seule fois, dans `fit()` et `load()`.
- Tri déterministe du dataset (`sorted()` sur `iterdir()`/`glob()`) : l'ordre des fichiers dépendait du système de fichiers, cassant la reproductibilité du split seedé entre machines (c'est pour cela que j'avais des léger écarts entre mes deux laptops).
- `.convert("RGB")` à l'ouverture des images : les catégories MVTec en niveaux de gris (grid, screw, zipper) plantaient sur `Normalize` (1 canal vs 3 attendus) - jamais détecté faute de les avoir testées.
- Masques redimensionnés en interpolation NEAREST (pas bilinéaire) : préserve des valeurs binaires 0/1, nécessaire pour un futur AUROC pixel.
- Résultats de référence régénérés sur deux catégories (bottle, cable) après correction.

### Résultats : avant/après correction (cable)
| | avant (bug) | après (corrigé) |
|---|---|---|
| PaDiM FPS | 42 (23.7ms) | 676 (1.5ms) |
| PaDiM VRAM/inférence | 488 Mo | 13 Mo |
| Conclusion | STFPM ~11× plus rapide | **PaDiM plus rapide que STFPM** |

Le classement s'inverse complètement : PaDiM (un seul forward + une multiplication) est plus rapide que STFPM (deux forwards), au prix d'une mémoire résidente plus élevée (mean/cov/inv_cov gardés en mémoire, ~375 Mo).

### Difficultés
- **Le bug a survécu à plusieurs relectures ciblées** de `predict()` sans être repéré - seul un audit complet (Claude) au bout d'un certain moment l'a fait ressortir. Principe retenu : review par IA à intégrer plus régulièrement.
 
### Décisions clés
- Adoption d'une approche plus systématique pour les benchmarks : séparation claire entre préparation des données, chargement des modèles et mesure des performances (FPS/VRAM).
- Nettoyage de la mémoire GPU entre les benchmarks pour éviter les interférences et obtenir des mesures plus fiables.

### Appris
Un bug de performance peut invalider une conclusion scientifique entière sans jamais produire d'erreur ni de résultat visiblement faux - PaDiM "fonctionnait", donnait le bon score, juste beaucoup trop lentement pour de mauvaises raisons (ma faute, mauvaise réflexion scientifique lors du développement). Mesurer une différence entre deux implémentations ne prouve rien sur les algorithmes eux-mêmes tant que chaque implémentation n'a pas été auditée pour des inefficacités évitables.

*Suite : review Claude Code globale sur l'état corrigé. Reste ouvert : AUROC pixel + visualisation des cartes d'anomalie*

---

## Date : début octobre 2026 (localisation, fidélité PaDiM, visualisation)

### Contexte
Ajout de la localisation (AUROC pixel) et de figures qualitatives. Relecture de `padim/model.py` contre le papier source (arXiv:2011.08785, section IV-B) : des écarts existaient depuis l'implémentation initiale.

### Réalisations
- **PaDiM aligné sur le papier** : racine carrée de l'Éq. 2 (le code calculait le carré de la distance), interpolation bicubic, flou gaussien σ=4 (`sigma` dans `padim.yaml`), `param_input_size` manquant ajouté. La carte est upsamplée à 256×256 dans `predict()`, comme celle de STFPM, pour être comparée au masque.
- **`evaluate()`** : AUROC pixel en plus de l'AUROC image. Accumulation en tableaux numpy (`np.concatenate`) plutôt qu'en listes Python, gain mémoire. Gardes : carte et masque de même taille, deux classes présentes côté image et côté pixel.
- **Dataset** : ordre de scan trié, `.convert("RGB")`, masques redimensionnés en NEAREST pour rester binaires.
- **Checkpoints** : `save()`/`load()` sur `AnomalyMethod`, `save_path` optionnel dans `train()`. PaDiM stocke `cov` et recalcule `inv_cov` au chargement.
- **`evaluation/benchmark.py`** : FPS (médiane, p95, p99) et VRAM (résidente, pic, coût par inférence), avec warm-up et `synchronize()`.
- **Visualisation** : `visualization/plots.py`, `io/save_fig.py` et `scripts/generate_anomaly_figures.py`. Figures par méthode et 4 figures de comparaison, avec une échelle de couleur commune par méthode.
- **Figures de référence committées** : `comparison/` (4) et `high_normal/` (6) du run `figure_20261004_123157`. Les 12 autres restent en local, les comparaisons les recouvrent.
- **Tests** : 89 passent en CI (`-m "not integration"`), 6 exclus car ils exigent le dataset ou les poids.

### Résultats (après corrections, GPU)
| | bottle image | bottle pixel | cable image | cable pixel |
|---|---|---|---|---|
| STFPM | 1.000 | 0.988 | 0.914 | 0.947 |
| PaDiM | 0.994 | 0.983 | 0.852 | **0.974** |

| FPS (cable) | PaDiM | STFPM |
|---|---|---|
| avant correction `inv_cov` | 42 | 463 |
| après toutes les corrections | 582 | 456 |

- VRAM résidente : PaDiM ~375 Mo (mean, cov, inv_cov), STFPM ~102 Mo. Coût par inférence : ~13 Mo contre ~10 Mo.
- Sur cable, le classement s'inverse entre image et pixel : STFPM gagne en image, PaDiM en pixel.

### Ce que montrent les figures (cable)
- Sur les anomalies bien détectées, les deux cartes tombent sur le masque. STFPM est plus net, PaDiM plus étalé (σ=4, grille 64×64).
- Les anomalies les plus ratées par les deux méthodes ont des masques en anneau autour d'un câble.
- Chaque méthode a aussi ses ratés propres : STFPM ne voit pas un grand défaut d'isolant que PaDiM détecte très bien, PaDiM localise un minuscule défaut que STFPM manque.
- L'échelle commune écrase la colonne STFPM en bleu (sa carte est un produit de trois cartes) : bleu veut dire score bas par rapport au pire du test set, pas absence de structure.

### Difficultés
- **Optimisation mémoire numpy** : en passant `pixel_labels` d'une liste de scalaires à une liste de tableaux, `.count()` devenait faux et `set()` plantait. passé sur les fonctions propre à numpy
- **Mismatch de résolution** (64×64 contre 256×256) : `F.interpolate` attend `(N,C,H,W)`, et un `reshape` dans le mauvais ordre ne lève aucune erreur.
- **`.append()` contre `.extend()`** sur les listes de valeurs pixel.

### Décisions clés
- Upsampling dans `predict()` plutôt que dans `evaluate()` : l'évaluation reste générique, chaque méthode garantit un contrat de sortie cohérent.
- Cartes gardées en mémoire (~39 Mo par méthode sur cable) plutôt qu'un second passage de `predict()`.
- Comparaison : une liste d'`idx` par figure, choisie par une méthode, puis les cartes des deux méthodes lues aux mêmes `idx`.
- Un run de référence par type de résultat (JSON et figures), au lieu de committer chaque lancement.
- Pas de module séparé pour valider les métadonnées de checkpoint : deux classes concrètes ne le justifient pas. 

### Appris
- Une explication (faux positifs ponctuels de PaDiM) ne vaut que si les figures la confirment. Elles montrent surtout des anomalies à score bas, communes aux deux méthodes.
- Deux métriques voisines (AUROC image et pixel) peuvent classer deux méthodes à l'envers sans contradiction.
- Vérifier une implémentation contre le papier, y compris les détails expérimentaux (interpolation, filtre, racine carrée).

*Suite : AUROC par type de défaut, échelle de couleur de STFPM, README avec tableau de résultats, config injectée dans les constructeurs.*

---

## Date : 10 octobre 2026 (AUROC par type de défaut sur cable)

### Contexte
Hypothèse du 4 octobre, non vérifiée : sur cable, les anomalies les plus ratées par PaDiM et STFPM seraient des `cable_swap` (anomalie logique). Les AUROC globaux (image : STFPM 0.914, PaDiM 0.852) mélangent 8 types de défauts et ne peuvent ni confirmer ni infirmer cette hypothèse. **Objectif :** un AUROC image par type de défaut, avec les checkpoints du tableau de référence (pas de réentraînement).

### Prédictions (écrites et commitées AVANT exécution sur cable)
- Classement du plus facile au plus dur (intuition, sans justification formelle, un seul classement pour les deux méthodes) : `combined`, `bent_wire`, `cut_inner_insulation`, `cut_outer_insulation`, `missing_cable`, `missing_wire`, `cable_swap`, `poke_insulation`.
- Règle de décision sur `cable_swap` :
  - AUROC <= 0.65 : compatible avec "aveugle" ;
  - entre 0.65 et 0.8 : non concluant
  - si >= 0.8 : hypothèse réfutée.

### Réalisations
- **Dataset** : chaque échantillon porte une clé `subcategory` = nom du dossier sous le split (`"good"` pour les normales), servie par `__getitem__`. Nommée `subcategory` et non `defect_category` pour ne pas la confondre avec `category` (`cable`, `bottle`…), le niveau au-dessus.
- **`evaluate()`** : collecte la sous-catégorie dans la même itération que le score et le label (alignement garanti même avec `shuffle=True`).
- **`_evaluate_by_subcategory`** : fonction pure (scores, labels, sous-catégories). Pour chaque type de défaut, positifs = ses échantillons anormaux ; négatifs = toutes les images normales, les mêmes pour tous les types (`n_normal` constant). Les normales sont repérées par le label et non par le nom `"good"` (métrique indépendante des noms de dossiers MVTec). Sortie triée par nom (JSON reproductible), `zip(strict=True)`, garde-fous "aucune normale" et "aucun défaut".
- **Tests** : 6 tests sur la fonction pure (longueurs différentes, sans normale, sans défaut, ordre trié, normales identifiées par le label).
- À compléter : tests d'`evaluate()` (clé présente, résultat identique avec et sans `shuffle`), script d'évaluation depuis les checkpoints, résultats.
- Test d'`evaluate()` ajoutés (clé subcategory présente et correcte)
- reference_check (comparaison d'un run avec un rapport de référence et ses tests)
- Script `compare_method_by_subcategory.py` : évalue les checkpoints par type de défaut, vérifie
contre le rapport de référence, puis sauvegarde le rapport avant de lever l'erreur si la vérification échoue.
- Résultats ajoutés au journal

### Difficultés
- **Garde-fous placés dans la boucle de tri** : ils s'exécutaient à chaque échantillon et levaient une erreur dès le premier. Cause : l'indentation. Le tri et la validation sont deux boucles successives, pas imbriquées.

### Décisions clés
- Une seule passe de `predict()` sur le test de cable, puis regroupement par type.
- Image-level d'abord. L'AUROC pixel par type reste à concevoir : le choix des pixels négatifs change le sens du chiffre.
- Pas de réentraînement : chargement des checkpoints du run de référence, pour rester comparable au tableau existant.

### Résultats
Run `compare_method_bysubcategory_cuda_20261011_162757` (checkpoints `*_cable_cuda_20261003_171414`, GPU). Vérification contre le rapport de référence : **pass**, écarts image et pixel de 0.0 pour les deux méthodes (modèles rechargés depuis le `.pt` = modèles évalués en mémoire le 3 octobre).

AUROC image par type de défaut (négatifs : les 58 images normales pour chaque type), lignes dans l'ordre de la prédiction (rang 1 = le mieux détecté, AUROC le plus haut) :

| Rang prédit | Rang réel STFPM | Rang réel PaDiM | Type | n anomalies | STFPM | PaDiM | delta (STFPM - PaDiM) |
|---|---|---|---|---|---|---|---|
| 1 | 3 | 3 | `combined` | 11 | 0.959 | 0.933 | +0.027 |
| 2 | 1 | 1 | `bent_wire` | 13 | 1.000 | 0.963 | +0.037 |
| 3 | 2 | 4 | `cut_inner_insulation` | 14 | 0.995 | 0.863 | +0.132 |
| 4 | 6 | 2 | `cut_outer_insulation` | 10 | 0.888 | 0.950 | −0.062 |
| 5 | 5 | 7 | `missing_cable` | 12 | 0.902 | 0.764 | +0.138 |
| 6 | 4 | 6 | `missing_wire` | 10 | 0.924 | 0.772 | +0.152 |
| 7 | 8 | 8 | `cable_swap` | 12 | 0.736 | 0.716 | +0.020 |
| 8 | 7 | 5 | `poke_insulation` | 10 | 0.879 | 0.855 | +0.024 |
| | | | **Global** | 92 | 0.914 | 0.852 | +0.061 |

**Observations :**
- Les checkpoints rechargés redonnent exactement les AUROC de référence (écart 0.0) mais sur la même machine et le même GPU.
- J'avais défini une hypothèse (cf. `## Date : 10 octobre 2026 (AUROC par type de défaut sur cable)`) :
 0.65 à 0.8 = non concluant. Résultat : STFPM 0.736, PaDiM 0.716, donc **non concluant**.
- A posteriori : `cable_swap` a l'AUROC le plus bas des 8 types pour les deux méthodes.
- PaDiM est seulement meilleur pour `cut_outer_insulation`.
- 10 à 14 images par type de défaut reste peu, ce qui peut limiter la robustesse de mes conclusions.


*Suite : Section du 17 octobre 2026*

---

## Date : 17 octobre 2026 (cable_swap : lecture des cartes et argmax)

### Contexte
Le 11 octobre, l'AUROC par type de défaut est ressorti "non concluant" sur `cable_swap` (STFPM 0.736, PaDiM 0.716).
Question : sur les 12 images `cable_swap`, où tombe la zone la plus chaude des cartes, et est-elle sur le masque ?

Règle de lecture de l'argmax, posée avant l'exécution : anneau blanc seulement, le cuivre n'est pas une anomalie dans cette catégorie.

### Réalisations
- `scripts/generate_cable_swap_figures.py` : charge les checkpoints du 3 octobre (`*_cable_cuda_20261003_171414`), prédit tout le test de cable, puis produit pour chaque méthode :
  - 12 figures en échelle de couleur par image (titre : indice, score, ratio au max global de la méthode) ;
  - un diagnostic des scores (médiane et max des 58 normales, scores des 12 swap triés, nombre de swap au-dessus du max normal, max global) ;
  - un test d'argmax : le pixel max de la carte est-il dans le masque ?
- Rapport : `outputs/reports/results_cable_swap_20261017_144717.json`.
- `generate_plots` : paramètre optionnel `title`.

### Résultats
Diagnostic des scores (cable test, 58 normales, 12 swap) :

| | PaDiM | STFPM |
|---|---|---|
| Médiane des normales | 11.75 | 0.00761 |
| Max des normales | 21.91 | 0.01418 |
| Plage des scores swap | 11.44 à 21.52 | 0.00665 à 0.01558 |
| Swap au-dessus du max normal | 0 | 1 |
| Max global | 28.12 (bent_wire) | 0.0801 (bent_wire) |

Argmax dans le masque (règle : anneau blanc seulement, le cuivre n'est pas une anomalie dans cette catégorie) :
- PaDiM : **5/12** (images 15, 16, 18, 20, 23).
- STFPM : **4/12** (images 15, 18, 21, 24).
- Les deux : 15, 18. Aucun des deux : 13, 14, 17, 19, 22.
- Hors #22 : PaDiM 5/11, STFPM 4/11.

Image 22 : les deux argmax sont dans le coin bas-gauche (PaDiM (255, 11), STFPM (242, 18)). C'est le score swap le plus haut des deux méthodes.
Ratio au max global, STFPM : non interprétable. Les swap vont de 0.083 à 0.195 et la pire normale est à 0.177, dans la même plage.

### Observations
- Image 22 : les deux argmax sont dans le coin bas-gauche. Sur les 3 normales `high_normal` de chaque méthode, ce coin est aussi chaud sur la carte, ce qui suggère un artefact plutôt qu'une anomalie réelle.
- Hors #22, l'argmax tombe sur l'anneau dans 5 images sur 11 (PaDiM) et 4 sur 11 (STFPM), avec du bruit autour des zones chaudes.
- Le score max pose un souci : une image normale à score élevé peut être confondue avec une anomalie. Ici, le max normal de PaDiM (21.91) dépasse les 12 scores swap.

### Hypothèses non vérifiées
- L'AUROC de `cable_swap` est peut-être flatté par #22. Non testé. Il faudrait recalculer l'AUROC en excluant cette image.

### Limites
n = 12 images. Plancher de hasard de l'argmax non mesuré : 5/12 et 4/12 ne se lisent ni comme "localise" ni comme "ne localise pas".

### Difficultés
- Manipuler les dictionnaires à travers deux boucles imbriquées (méthode, puis image), en gardant la cohérence entre indices et scores.
- Confusion d'indice entre #22 et #23, détectée en recoupant le ratio du titre (0.195 × 0.0801 ≈ 0.0156).

### Décisions clés
- Règle de l'argmax : anneau seulement, le cuivre n'est pas considéré comme une anomalie.
- Chantier clos sans mesurer le plancher de hasard : Le but était de comprendre le comportement des méthodes sur les anomalies visibles, pas de produire une évaluation statistique rigoureuse.
- Les 24 PNG ne sont pas versionnés.

### Appris
- Apprendre à se poser les bonnes questions : qu'est-il judicieux de mesurer et d'analyser qualitativement, et qu'est-ce qui est du bruit à ignorer pour ne pas fausser l'interprétation.
- Certaines métriques peuvent être trompeuses si elles ne sont pas interprétées dans le bon contexte.
- Un score élevé n'est pas une localisation correcte : #22 a le score swap le plus haut des deux méthodes, pour une mauvaise raison.
- Une impression se vérifie par un comptage : "ça a l'air de bien détecter" a été confronté à 5/12 et 4/12.
- Le ratio au max global est difficile à interpréter lorsque la distribution des scores est lourde comme STFPM.

---

## Date : 5 novembre 2026 (seuil de décision : règle pré-enregistrée)

### Règle (écrite avant exécution)

1. **Seuil de décision :** T = P95 des scores de calibration ; une image est anormale si score >= T.
2. **Découpage n images :** J'ai décidé de prendre 224 - floor(224 * 0.2) = 224 - 44 = 180. Donc 44 qui seront utilisées pour la calibration
puis de ces 180 images, 20% seront utilisées pour la validation (STFPM), soit 36 images ce qui ramène à 144 images pour l'entraînement.
Pour assurer une homogénéité dans la comparaison des modèles, 144 seront utilisées pour l'entraînement de chaque modèle. Même découpage et même seed  [Voir le fichier de configuration](../configs/common.yaml).
3. **Percentile P95 :** J'ai décidé d'utiliser un p95 des scores de chaque modèle entraîné calculé sur les 44 normales de calibration comme seuil de décision pour déterminer si une image est considérée comme anormale.
np.percentile(scores, 95) avec une interpolation linéaire. Un seuil trop haut risque de classer trop peu d'images comme anormales (faux négatifs), tandis qu'un seuil trop bas risque de générer trop de faux positifs (déclaré anomalie à tort).
4. **Convention sur le signe :** J'utilise un >= et non > car pour moi une image avec un score exactement égal au seuil doit être considérée comme anormale (meme si cela risque d'arriver rarement sur float).
5. **Ce qui est attendu :** Je m'attends à un taux de 5% de faux positifs soit 50 fausses alarmes sur 1000 pièces normales. Pour les faux négatifs en revanche, inconnus. Estimation fragile sur 44 images.
6. **Ce que mesure le test :** Precision / Recall / F1 sur les 58 normales et les 92 anomalies (cat : cable), jamais utilisé pour fixer le seuil.
7. **Angle mort :** Les modèles entraînés sur ces 144 images sont un nouveau run. Les AUROC de référence (224 images, `*_cable_cuda_20261003_171414`) restent la baseline gelée. Non comparables directement aux nouveaux AUROC

Batch size = 32 mais cette fois ci avec drop_last = False car 144 mod 32 = 16, donc le dernier batch ne sera pas complet mais sera tout de même utilisé pour correspondre à 144 images peu importe la méthode (papiers stfpm section 4.2).

### Résultats et analyse

La run provient de  `threshold_protocol_cuda_20261107_193810`

- Device : cuda
- Nom GPU : GeForce RTX 3070 Ti
- Batch Size : 32

| Metric | PaDiM | STFPM |
|-------|-------|-------|
| Nombres d'images totale | 224  | 224 |
| Nombres d'images calibration | 44 | 44 |
| Nombres d'images validation | N/A | 36 |
| Nombres d'images entraînement | 144 | 144 |
| Threshold percentile| P95 | P95 |
| Threshold | 16.9144 | 0.0122 |
| n scores >= Threshold (sur les 44 de calibration) | 3 |  3 |
| Precision | 0.8596 | 0.9688 |
| Recall | 0.5326 | 0.6739 |
| F1 | 0.6577 | 0.7949 |
| TP | 49 | 62 |
| FP | 8 | 2 |
| FN | 43 | 30 |
| TN | 50 | 56 |
| AUROC IMAGE | 0.8381 | 0.9359 |
| AUROC PIXEL | 0.9725 | 0.9474 |

Sur cette machine (RTX 3070 Ti, torch 2.13.0+cu132), avec le seed 42 et cudnn_deterministic: true, réentraîner reproduit exactement les mêmes modèles et les mêmes résultats. Jusqu’ici, seul le rechargement de checkpoints était vérifié.

LIMITE : un seul run a été effectué.

#### Observations
On observe globalement un meilleur comportement de STFPM par rapport à PaDiM.
Taux de faux positif : 8/58 (13,8%) et 2/58 (3,4%).
Taux de faux négatif : 43/92 (46,7%) et 30/92 (32,6%).
Au dela d'un score global, on constate que STFPM présente une meilleure détection des anomalies, dans mon cas j'estime qu'il est plus fiable d'avoir un meilleur score sur les le recall (faux négatifs).
Sur mes attentes, STFPM est en dessous de mes 5% prévus, PaDiM est bien au dessus. (pour les FP)

### Hypothèses sur l'écart de faux positifs

PaDiM est passé de 6,8% en calibration (3/44) à 13,8% en test.

### Hypothèses sur l'écart de faux positifs

PaDiM est passé de 6,8 % en calibration (3/44) à 13,8 % en test (8/58).

1. Les images : il est possible que certaines images de test soient bien plus différentes que celles du jeu de calibration (éclairage, texture, bruit...). **Vérification** : récupérer les noms des 8 normales classées anormales par PaDiM, vérifier si les 2 faux positifs de STFPM en font partie, puis examiner les cartes d'anomalie pour comprendre pourquoi PaDiM échoue sur ces cas.
2. Hasard d'échantillon : il est possible que l'écart soit dû au hasard, avec seulement 58 normales en test. **Vérification** : Calculer la probabilité d'observer au moins 8 faux positifs sur 58 avec taux de 5% (loi binomiale).
3. Seuil instable : le seuil dépend du P95 sur 44 images, donc des 3 scores les plus hauts. **Vérification** : garder le même modèle et ré-échantillonner les 44 scores de calibration avec remise, répéter par ex 1000 ou 2000 fois avec p95 pour mesurer la variation du seuil.

Ces vérifications ne seront pas prévues pour l'instant.

## 2026-11-15 : Artefact de déploiement et run de vérification

### Contexte
J'ai défini l'architecture de tracabilité et les clés requises pour le bon fonctionnement du /predict. 

L'objectif est de s'assurer que le modèle et ses poids peuvent être correctement chargés et utilisés par le endpoint /predict, en garantissant la cohérence des seuils et des artefacts associés. Le threshold est dans le même fichier que les poids pour assurer cette cohérence.

### Changements

Pour ce faire j'ai créer : 
- deux nouvelles signatures pour les modèles : `get_state` et `load_state` qui permettent de récupérer l'état complet du modèle et de le restaurer à partir de cet état.
- artifact.py : création d'un fichier qui permet de tout récupérer et gérer. Config, modèles, poids, seuils,...
- common.yaml : modification et ajout de la version exacte des poids : retiré DEFAULT, car si un jour le modèle vient à changer, les résultats ne seront plus bon.
- run_threshold_protocol.py : Modification du script pour utiliser les fonctions et signature nécessaire.

Commit : `9cf39c46e2609ca76dd8ba0ab5f5fe8820d66035` et `f09eb1cf3b59f4bab56a97b1ebba9de61f53d156`

### Règle pré-enregistrée (écrite avant le lancement)
- But du run : produire les artefacts et vérifier que les changements (get_state, poids explicites, script) ne modifient pas les résultats.
- Référence : `threshold_protocol_cuda_20261107_193810`
- Critère : T, calibration >= T, Precision / Recall / F1 et AUROC identiques au bit près, comparés dans le JSON.
- Si écart : j'investigue la cause. Le run officiel reste celui du 7 novembre, et les artefacts de ce run ne servent pas tant que l'écart n'est pas expliqué.

Valeurs de référence (run du 7 novembre) :
| | PaDiM | STFPM |
|---|---|---|
| T | 16.9144 | 0.012234 |
| Calibration >= T | 3/44 | 3/44 |
| Precision / Recall / F1 | 0.8596 / 0.5326 / 0.6577 | 0.9688 / 0.6739 / 0.7949 |
| AUROC image / pixel | 0.8381 / 0.9725 | 0.9359 / 0.9474 |

### Résultats
- Run `threshold_protocol_cuda_20261115_142709` : diff `jq` identique (seuls les noms de checkpoint diffèrent). Mais `git_dirty` = True dans les artefacts : la correction du `.gitignore` n'était pas commitée au lancement.
- Run `threshold_protocol_cuda_20261115_152950` (commit `e1b8a6c`) : diff identique, `git_dirty` = False, T rechargé exact (PaDiM 16.914419746398927, STFPM 0.012233683140948417).
- Résultat ok. Les artefacts officiels pour l'API sont ceux de `152950`.

### Observations
- `load_artifact` accepte les deux artefacts : config, version du format et clés sont valides.
- `git_dirty` est figé à la construction de l'artefact : recharger un ancien artefact ne le recalcule pas.

### Appris
- Dans un `.gitignore`, `*` ne traverse pas les `/` : `outputs/figures/*.png` ne couvre pas les sous-dossiers, il faut `**/*.png`.
- `weights="DEFAULT"` est un alias qui dépend de la version de torchvision : nommer les poids explicitement (`IMAGENET1K_V1`).
- `torch.load(weights_only=True)` refuse les types non standards (`TorchVersion`, `np.float64`) : ne stocker que des types Python et des tenseurs.

---

## 2026-11-28 : API FastAPI (/health, /predict, /metrics)

### Contexte

Mise en place d'une API pour servir les prédictions et les métriques observées en ligne et hors ligne.
**Streamlit** servira l'interface utilisateur pour la visualisation et l'interaction, tandis que l'API FastAPI gérera les requêtes de prédiction et les métriques.
**Feedback Loop :** L'humain sera impliqué dans la validation des prédictions et pourra fournir des annotations ou corrections, qui seront ensuite utilisées pour améliorer les modèles.

### Décisions
- Réponse de /predict :
```json
{
  "prediction_id": "uuid4 unique, sert à rattacher une correction humaine (feedback loop)",
  "decision": "normal ou anomaly (règle score >= T)",
  "anomaly_score": "score de l'image (max de la carte)",
  "threshold": "seuil T du modèle",
  "model_name": "padim ou stfpm",
  "model_run_id": "run_id de l'artefact, remonte aux poids, au commit et au dataset",
  "category": "catégorie du dataset",
  "image": {"height": "hauteur reçue, avant resize", "width": "largeur reçue, avant resize"},
  "inference_time_ms": "durée de predict() seul (transfert GPU inclus, prétraitement exclu)",
  "created_at": "date de la prédiction, ISO 8601 UTC",
  "anomaly_map_png": "PNG base64 de la carte, uniquement si return_map=true, sinon null"
}
```
- Réponse de /metrics :
```json
{
  "started_at": "heure ISO 8601 à laquelle l'API est prête (après la chauffe) : les compteurs online partent de là",
  "models": [
    {
      "model_name": "Nom du modèle",
      "category": "catégorie du dataset",
      "model_run_id": "ID du run du modèle stocké qui sert de référence",
      "offline": {
        "source": "Source des métriques hors ligne (offline_test_set)",
        "report_path": "chemin du rapport JSON du run, relatif à la racine",
        "precision": "score précision",
        "recall": "score rappel",
        "f1": "score F1",
        "TP": "nombre de vrais positifs",
        "FP": "nombre de faux positifs",
        "FN": "nombre de faux négatifs",
        "TN": "nombre de vrais négatifs",
        "roc_auc": "score ROC AUC",
        "roc_auc_pixel": "score ROC AUC au niveau pixel",
        "n_samples": "nombre d'échantillons"
      },
      "online": {
        "n_predictions": "nombre de prédictions de l'API depuis chaque démarrage",
        "n_anomaly": "nombre d'anomalies détectées",
        "anomaly_rate": "taux d'anomalies détectées",
        "window_size": "capacité maximale de la fenêtre de latences (10 000)",
        "latency_window_count": "nombre de latences actuellement dans la fenêtre",
        "latency_p50_ms": "latence médiane (p50) en ms",
        "latency_p95_ms": "latence 95e percentile (p95) en ms",
        "latency_mean_ms": "latence moyenne en ms",
        "latency_max_ms": "latence maximale en ms",
        "inference_fps_estimate": "estimation du nombre d'inférences par seconde (1000 / p50)"
      }
    }
  ]
}
```
- Carte d'anomalie : PNG sur demande, échelle fixée [0, 2T] en grayscale.
- /metrics :
  - offline depuis le report du run, avec vérification run_id + T afin de garantir la cohérence des métriques
  - online en mémoire, remis à zéro au redémarrage : pour la V1 il n'y a pas de persistance des métriques en ligne.
- Une deque par modèle (default_factory) bornée à 10 000 latences, une inférence de chauffe au démarrage (non comptée dans /metrics), et modification du make clean qui ne s'occupe plus que des caches.

### Changements
- `api/app.py`, `api/schemas.py`, `configs/api.yaml`
- `build_image_transform` (dataset.py), `is_anomaly` (threshold.py)
- Makefile (`api`, `clean`), CI (extra `serve`)
Commits : 2ec6713, 5b4bc5b, c732077, 381fd65

### Résultats
- Smoke test GPU, artefacts `152950` : PaDiM good/000 -> score 12.10368537902832, "normal" (identique au chemin d'évaluation).
- Carte STFPM : normale presque noire, bent_wire/000 -> zone claire localisée.
- /metrics : offline identique au JSON du run ; online, 3 prédictions PaDiM, p50 2,0 ms, max 25,6 ms.
- CI rouge sur 2ec6713 (app.py non formaté ; fastapi absent de la CI), puis verte.

### Observations
J'ai observé que les métriques en ligne sont remises à zéro au redémarrage, ce qui peut affecter l'interprétation des résultats si l'API est redémarrée fréquemment.
J'ai également remarqué qu'il était plus judicieux de mettre un p50 et un p95 pour mieux représenter la distribution des latences en ligne car une simple mean est sensible aux valeurs extrêmes (comme sur les 3 essais avec deux < 2 ms et une > 25 ms).
Malgré la chauffe, certaines requêtes restent lentes (~25 ms contre ~2 ms) : l'effet de la chauffe n'est pas mesuré et la cause de ces requêtes lentes n'est pas établie.

### Appris
J'ai appris que default_factory crée une deque par instance : sans lui, une seule deque serait partagée et mélangerait les latences de PaDiM et de STFPM.
J'ai aussi appris que maxlen borne la fenêtre : la mémoire reste fixe (10 000 floats par modèle) et les anciennes latences sortent automatiquement, donc les percentiles décrivent le comportement récent.

---

## 2026-11-28 : Docker (image CPU, docker compose)

### Contexte
Lancer l'API d'une seule commande (`docker compose up`), dans un environnement identique quelle que soit la machine.

### Décisions
- Artefacts et reports montés en volume, en lecture seule, et non copiés dans l'image : un report va avec son artefact, et changer de modèle (par exemple après une promotion du feedback loop) ne demande aucun rebuild. L'image se construit depuis un clone propre.
- Image CPU d'abord (portable, plus légère) ; GPU et Jetson en Phase 2.
- Poids ImageNet téléchargés pendant le build (nom lu dans common.yaml), pour éviter un téléchargement à chaque démarrage.
- Utilisateur non-root, port publié uniquement sur 127.0.0.1.
- `restart: unless-stopped` (retour après un crash ou un reboot, sauf arrêt volontaire), healthcheck sur /health en Python (pas de curl dans l'image slim), logs bornés à 3 × 10 Mo.
- Publication des artefacts pour des tiers : reportée au moment de publier.

### Changements
- `Dockerfile`, `.dockerignore`, `docker-compose.yml`
Commits : 34dbb79

### Résultats
- Contexte de build : 791 Ko grâce au `.dockerignore`.
- Image : 1,81 Go sur disque, 416 Mo compressés ; dépendances ~1,1 Go ; poids ImageNet 45 Mo.
- `docker compose up` : /health OK, modèles sur CPU ; conteneur `healthy` en 4 s ; 748 Mio de RAM au repos.
- PaDiM good/000 : CPU 12.10379409790039 contre GPU 12.10368537902832 (écart 1,09e-4), même décision.
- STFPM bent_wire/000 sur CPU : 0.0474, "anomaly".
- Latence CPU : 16 ms (PaDiM), 23 ms (STFPM), n = 1.

### Observations
Les scores CPU et GPU ne sont pas identiques au bit près : sans effet ici, mais une image dont le score est très proche de T pourrait changer de décision selon le matériel.
Un premier conteneur ne publiait aucun port malgré une configuration correcte : il a fallu le recréer (`docker compose down` puis `up --force-recreate`).

### Appris
Le cache des couches : copier les fichiers de dépendances avant le code évite de réinstaller torch à chaque modification.
`RUN` s'exécute une fois au build, `CMD` à chaque démarrage du conteneur.
Dans un conteneur, l'API doit écouter sur 0.0.0.0, et le venv n'est pas activé : il faut l'ajouter au PATH.
Mesurer avant d'optimiser : le cache uv semblait peser 1,1 Go, mais ce sont des liens physiques partagés avec le venv.

---

## 2026-11-28 : Dashboard Streamlit et /models

### Contexte
J'ai ajouté un dashboard Streamlit pour interagir avec l'API et visualiser les modèles disponibles via l'endpoint /models.
Cette interface permet de visualiser les modèles disponibles, les métriques de référence (report du run) ainsi que les paramètres de décision. Elle permet également de vérifier l'état de l'API, et d'interagir avec elle pour lancer des inspections.

### Décisions
- Le dashboard est un pur client HTTP de l'API : le but est simplement d'interagir via requête afin d'éviter de recharger des poids ou du code, ainsi nous n'avons qu'une source de vérité unique pour les modèles et les décisions.
- GET /models séparé de /health : /health reste un test de vie minimal (appelé toutes les 30 s par le healthcheck), tandis que /models décrit ce qui est servi (modèle, run_id, seuil T, règle de décision), ce qui permet au dashboard d'afficher T avant toute inspection.
- Sidebar (état de l'API, config du modèle) ; page : inspection, historique de session, métriques.
- Historique de session seulement : aucune persistance avant le feedback loop.
- Conteneur séparé sans torch, démarré une fois l'API healthy.

### Changements
- `api/app.py`, `api/schemas.py` (/models), `dashboard/client.py`, `dashboard/app.py`, `dashboard.Dockerfile`, `docker-compose.yml`, `pyproject.toml` (extra dashboard), CI (extra dashboard)
Commits : a8c3bb9

### Résultats
- Deux services healthy ; image dashboard 823 Mo (sans torch) contre 1,81 Go pour l'API.
- STFPM bent_wire/000 : ANOMALY, 0.0474 ; good/000 : NORMAL, 0.00906.
- /metrics après 2 inspections : n_predictions 2, anomaly_rate 0.5, p50 24.23 ms, FPS estimés 41.27.
- CI rouge sur a8c3bb9 (extra dashboard absent du job test), puis verte.

### Observations
- Le dashboard récupère correctement la liste des modèles via /models.
- L'état de l'API est affiché dans la sidebar.
- Les inspections sont historisées côté client, mais l'historique est perdu au rafraîchissement de la page.
- Le conteneur dashboard démarre uniquement après que l'API est healthy (depends_on).
- Les métriques online sont mises à jour par l'API à chaque inspection et s'affichent au rafraîchissement du dashboard.

### Appris
- Le dashboard peut fonctionner sans charger de modèles ni de poids, ce qui économise de la RAM (image de 823 Mo sans torch contre 1,81 Go) et simplifie le déploiement.
- Séparer /health (test de vie) et /models (description de ce qui est servi) garde chaque endpoint à un seul rôle.
- L'historisation côté client permet de conserver un suivi des inspections sans complexité côté serveur, au prix de sa perte au rafraîchissement.
- Le CI n'installe que les extras déclarés dans le workflow : chaque nouvel extra utilisé par les tests doit y être ajouté.

---

## 2026-11-28 : Rapport PDF de session d'inspection

### Contexte
Livrable "rapport PDF automatique" de la Phase 1 : après une session d'inspection dans le dashboard, pouvoir télécharger un rapport qui résume ce qui a été testé, avec quel modèle, et sa référence hors ligne.

### Décisions
- Rapport de session (généré par le dashboard à la demande) plutôt qu'un rapport d'évaluation par run ou un rapport d'exploitation périodique : c'est faisable avec les données existantes.
- Statistiques de session calculées depuis l'historique de session, jamais depuis /metrics (qui compte depuis le démarrage de l'API et peut inclure d'autres sessions).
- P/R/F1 étiquetés "test set hors ligne" : une session n'a aucune vérité terrain, le rapport donne les décisions du modèle, pas leur exactitude.
- Rapport limité au modèle sélectionné, l'historique pouvant en mélanger plusieurs.
- Vignettes des anomalies seulement, 20 au maximum (scores les plus élevés), réduites à 384 px, sans renormalisation.

### Changements
- `dashboard/report.py` (nouveau), `dashboard/client.py`, `dashboard/app.py`, `pyproject.toml` (extra dashboard), `uv.lock`, tests
Commit : <hash>

### Résultats
- Session réelle, 4 inspections STFPM : 2 anomalies, 2 normales, p50 27.70 ms, p95 33.67 ms, max 34.35 ms (vérifiés à la main).
- Vignettes : zone chaude localisée sur le défaut pour les deux anomalies (scores 0.0701 et 0.0474).
- PDF de 62,5 Ko pour cette session ; pire cas testé à 20 vignettes : 1,22 Mo.
- 229 tests passent.

### Observations
Le rapport contient deux lignes nommées 000.png, une normale et une anomalie, venant de deux dossiers différents : le nom de fichier seul ne permet pas de savoir quelle image a donné quel résultat.

### Appris
Une métrique doit être rattachée à la bonne fenêtre : les statistiques de session et celles de /metrics peuvent coïncider (API redémarrée juste avant) mais ne mesurent pas la même chose.
Pour rattacher une correction humaine à une image (feedback loop), il faudra identifier chaque image par une empreinte de son contenu, pas par son nom.