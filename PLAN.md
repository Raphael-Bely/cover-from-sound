# cover-from-sound — Plan et architecture

> Générer la pochette d'un single à partir de son audio.
> Projet d'IA musicale, ENSEIRB-MATMECA 3A, soutenance le **mercredi 13 janvier 2027**.

---

## 1. Question scientifique

**Un morceau de musique contient-il assez d'information pour en déduire une pochette crédible, au-delà de son simple genre ?**

Sous-questions :
1. Quelles couches de MERT portent l'information utile à l'image : timbre, rythme, harmonie ?
2. Un encodeur purement musical (MERT) fait-il mieux qu'un encodeur déjà relié au langage (CLAP) ?
3. Faut-il écouter tout le morceau, ou un extrait de 5 s suffit-il ?

**Contribution par rapport à l'existant :**
- [Marien et al. 2022](https://arxiv.org/abs/2207.07162) : GAN en 128×128 conditionné par des descripteurs Spotify.
- [Music2P 2024](https://arxiv.org/abs/2408.01651) : passe par une description textuelle de la musique.
- [SonicDiffusion 2024](https://arxiv.org/abs/2405.00878) : CLAP vers Stable Diffusion, mais sur des sons généraux.

Ici, la chaîne part de représentations **MERT**, porte sur des **pochettes de singles**, et chiffre l'apport de l'audio par rapport au genre seul.

---

## 2. Architecture

On n'entraîne que le traducteur : les trois gros modèles restent gelés. La vraie pochette sert à deux moments différents :
- **à l'entraînement**, son vecteur CLIP est la cible du traducteur (paires du **train**) ;
- **à l'évaluation**, elle sert de référence pour juger la pochette générée (paires du **test**, artistes jamais vus).

### Entraînement

Stable Diffusion n'intervient pas : on compare directement des vecteurs pré-calculés.

```mermaid
flowchart LR
    A[Audio 30 s<br/>24 kHz] --> B[MERT-v1-330M<br/>GELÉ]
    B -->|6 fenêtres × 25 couches × 1024| C[TRADUCTEUR<br/>ENTRAÎNÉ]
    C -->|vecteur prédit 1024| L{{Perte<br/>InfoNCE + MSE}}
    G[Vraie pochette<br/>train] --> H[CLIP ViT-H/14<br/>GELÉ]
    H -->|vecteur cible 1024| L
    L -.->|rétropropagation| C
```

### Génération et évaluation

CLIP n'est plus utilisé pour encoder la pochette d'entrée : le traducteur fournit directement le vecteur à IP-Adapter.

```mermaid
flowchart LR
    A[Audio 30 s<br/>test] --> B[MERT<br/>GELÉ]
    B --> C[TRADUCTEUR<br/>entraîné, figé]
    C -->|vecteur 1024| D[IP-Adapter SD1.5<br/>GELÉ]
    D --> E[Stable Diffusion 1.5<br/>GELÉ]
    E --> F[Pochette générée<br/>512×512]
    F --> M{{Métriques<br/>CLIP, KID, genre, test humain}}
    G[Vraie pochette<br/>test] --> M
    C -->|vecteur prédit| R{{Recall@K<br/>sans générer d'image}}
    G -->|via CLIP| R
```

### 2.1 Composants

| Bloc | Modèle | Entrée → sortie | Statut |
|---|---|---|---|
| Encodeur audio | [`m-a-p/MERT-v1-330M`](https://huggingface.co/m-a-p/MERT-v1-330M) (ou 95M pour itérer vite) | audio 24 kHz → 75 vecteurs/s × 25 couches × 1024 | gelé |
| **Traducteur** | à nous | MERT → vecteur dans l'espace CLIP image (1024) | **entraîné** |
| Encodeur image (cible) | OpenCLIP ViT-H/14, celui d'IP-Adapter | pochette → vecteur 1024 | gelé, utilisé seulement à l'entraînement |
| Générateur | [IP-Adapter SD1.5](https://huggingface.co/h94/IP-Adapter) + Stable Diffusion 1.5 | vecteur 1024 → image | gelé |

MERT-330M est conçu pour des contextes de 5 s, d'où la découpe en fenêtres. Sa licence est CC BY-NC 4.0, ce qui convient à un usage académique.

### 2.2 Le traducteur

```
pour chaque fenêtre de 5 s : 25 couches × 1024
  → moyenne pondérée des couches (poids appris, softmax)   → 1024
  → projection linéaire                                    → 512
6 fenêtres + encodage de position
  → Transformer 2 couches, 4 têtes, dropout 0.1
  → pooling par attention                                  → 512
  → MLP 512 → 1024 → 1024                                  → prédiction CLIP image
```

L'ensemble fait quelques millions de paramètres. Il reste volontairement petit, car on n'aura que quelques milliers de paires.

Les poids appris sur les couches répondent directement à la sous-question 1, et feront une figure à l'oral.

### 2.3 Fonction de coût

- **InfoNCE** sur les vecteurs normalisés : chaque musique doit être plus proche de sa pochette que des autres pochettes du batch. C'est ce qui rend l'audio discriminant.
- **MSE** sur les vecteurs bruts : IP-Adapter attend un vecteur de la même échelle que ceux produits par l'encodeur CLIP. Sans ce terme, la génération peut dériver.

`L = InfoNCE(τ appris) + λ · MSE`, avec λ ≈ 1 à régler.

### 2.4 Pré-calcul

On ne fait passer MERT et CLIP qu'**une seule fois** sur les données, puis on stocke les sorties :

| Donnée | Taille par paire | Pour 10 000 paires |
|---|---|---|
| MERT-330M, moyenne par fenêtre de 5 s et par couche, fp16, **1 extrait** | 6 × 25 × 1024 × 2 o ≈ 0,3 Mo | ≈ 3 Go |
| Idem avec **3 extraits** par titre en train (voir 3.6) | ≈ 0,9 Mo | ≈ 8 Go |
| MERT-330M, moyenne sur le morceau entier (sous-question 3) | 25 × 1024 × 2 o ≈ 50 Ko | ≈ 0,5 Go |
| MERT-95M, CLAP, descripteurs librosa (voir 4.2) | < 0,3 Mo | < 3 Go |
| CLIP ViT-H/14 de la pochette, float32 | 1024 × 4 o = 4 Ko | ≈ 40 Mo |

Toutes les entrées de l'ablation doivent être extraites **avant** de supprimer l'audio : CLAP attend du 48 kHz, MERT du 24 kHz.

L'entraînement du traducteur se fait ensuite sur ces fichiers : quelques minutes par expérience sur GPU. Stable Diffusion ne sert qu'à l'évaluation et aux démos.

### 2.5 Extensions possibles, si le temps le permet

1. **Prior de diffusion** dans l'espace CLIP, à la place du MLP final. Il évite de prédire une « pochette moyenne » et permet plusieurs pochettes pour un même morceau.
2. **Affinage par la perte de diffusion** : propager le gradient à travers Stable Diffusion gelé jusqu'au traducteur. Plus lourd en mémoire.
3. **MERT affiné contre les pochettes** : dégeler les dernières couches de MERT et les entraîner avec le traducteur, avec la même perte. MERT apprend alors à écouter ce qui compte pour une pochette. Ça casse le pré-calcul : l'audio repasse dans MERT à chaque batch, il faut donc **garder l'audio** et un GPU de 48 Go. Risque de surapprentissage élevé avec quelques milliers de paires : n'affiner que 2 à 4 couches, et surveiller la validation.

---

## 3. Données

### 3.1 Source

- **Métadonnées** : [JamendoMaxCaps](https://huggingface.co/datasets/amaai-lab/JamendoMaxCaps), sur la liste des datasets ISMIR. 362 000 titres **instrumentaux** Jamendo, avec identifiant, artiste, album, licence, tags, lien audio et lien image. On ne télécharge pas son audio (1 To) : seulement les fichiers JSONL de métadonnées, environ 5 Go.
- **Audio et pochettes** : récupérés à l'unité chez Jamendo, via les liens des métadonnées. Pochette en 600×600.

### 3.2 Définition d'un « single »

Le but est d'avoir une pochette pour un seul morceau. On garde un titre si :
1. son album ne contient que ce titre ;
2. le titre du morceau est identique au nom de l'album ;
3. `audiodownload_allowed = true`.

**Estimation** sur 8 fichiers de 2015 à 2023 (il y en a 1 170 au total) : 1 013 titres retenus pour 344 artistes. La plupart des sorties à un titre datent d'après 2015. L'objectif est de **5 000 à 10 000 paires** après nettoyage, à confirmer sur l'ensemble des métadonnées.

4. durée ≥ 45 s, pour pouvoir prendre 30 s sans l'intro (voir 3.6).

### 3.3 Nettoyage

**Métadonnées**
- Dédoublonner par `id` : environ 70 % des lignes sont répétées d'un fichier à l'autre.
- Plafonner à 5 titres par artiste, pour éviter que quelques producteurs de musique d'illustration dominent.
- Vérifier sur un échantillon, via l'API Jamendo, que l'album n'a vraiment qu'un titre. JamendoMaxCaps ne contient que les titres instrumentaux, et peut donc cacher des titres chantés.

**Pochettes**

| Problème | Détection | Action |
|---|---|---|
| Pochette par défaut de Jamendo | Hachage perceptuel : les hachages les plus fréquents du dataset | Supprimer |
| Pochettes identiques ou quasi identiques | Distance entre hachages perceptuels | Garder une seule paire |
| Image trop petite ou non carrée | Taille du fichier téléchargé | Supprimer sous 300 px ; recadrer au centre sinon |
| Image NSFW | Classifieur | Supprimer |
| Pochette faite uniquement de texte, photo de l'artiste, image générée par IA | Score CLIP zéro-shot | **Signaler** dans la table, sans supprimer. On décide après avoir vu les proportions |

Regarder à la main une centaine de pochettes tirées au hasard, avant et après nettoyage.

### 3.4 Genres

Ils servent à trois choses : la baseline « genre seul », l'entrée « genre » de l'ablation (4.2), et l'équilibre des genres entre train, val et test.

- **Source** : les tags de genre de JamendoMaxCaps.
- **Regroupement** en 10 à 15 macro-genres (electronic, ambient, rock, hip-hop, classical, soundtrack…) via une table de correspondance versionnée, `data/genre_map.csv`. Les tags bruts sont trop nombreux et trop rares pour être utilisés tels quels.
- Un titre peut avoir **plusieurs genres** : l'entrée de l'ablation est donc un vecteur **multi-hot** (une case à 1 par genre présent).
- **Genre principal** : le premier tag, après regroupement. Il sert au découpage stratifié et au prompt de la baseline texte.
- **Titres sans genre** : à compter. S'ils font moins de 10 % des données, les retirer ; sinon, classe « unknown ».

### 3.5 Pochettes

- Téléchargées en 600×600, en JPEG.
- Pour CLIP : prétraitement standard d'OpenCLIP (224×224).
- Pour le KID et les figures : recadrage au centre en 512×512, la taille des images générées.

### 3.6 Extraits audio

Un titre dure plusieurs minutes, mais le traducteur ne voit que 30 s (6 fenêtres de 5 s). Il faut donc choisir **quels** 30 s.

- **Prétraitement** : passage en mono, rééchantillonnage en 24 kHz pour MERT et en 48 kHz pour CLAP.
- **On évite l'intro** : les extraits sont pris entre 10 % et 90 % de la durée. Les intros et les fins sont souvent calmes et peu représentatives du morceau.
- **En entraînement : 3 extraits de 30 s par titre**, à des positions différentes. À chaque époque, on tire un des trois au hasard. Le traducteur entend un son un peu différent, mais doit toujours prédire **la même pochette**. C'est de l'augmentation de données gratuite : le modèle apprend ce qui est commun au morceau entier, au lieu d'apprendre par cœur un passage précis.
- **En validation et en test : un seul extrait fixe**, centré sur le milieu du morceau, pour que les résultats soient reproductibles.
- **Pour la sous-question 3** (« faut-il écouter tout le morceau ? ») : on stocke aussi la moyenne de MERT sur le morceau entier, 25 × 1024 par titre.

### 3.7 Découpage

- 80 % / 10 % / 10 %, **séparé par artiste** : aucun artiste du test n'apparaît à l'entraînement. Sinon, le modèle reconnaît l'artiste au lieu d'écouter la musique.
- **Stratifié par genre principal** (`StratifiedGroupKFold`, groupes = artistes), pour que les trois ensembles aient la même distribution de genres.
- **Vérification automatique** : l'intersection des artistes entre les ensembles est vide.
- **La validation** sert à régler τ, λ et l'arrêt anticipé. **Le test** est figé (`data/ids/test.txt` dans le dépôt) et n'est plus regardé avant les résultats finaux.
- **Sous-ensemble du test humain** : 40 à 50 titres du test, équilibrés par genre, choisis **avant** de voir les générations, pour ne pas sélectionner les plus beaux exemples.

### 3.8 Table de référence et reproductibilité

Une seule table, `data/singles.parquet`, une ligne par titre :

`id, artist_id, album_id, titre, durée, année, licence, tags_bruts, genres, genre_principal, split, cover_hash, flags (texte, photo, IA), extraits (positions en secondes)`

- Le split est **une colonne de cette table** : aucun script ne refait son propre découpage.
- **Clé de jointure : `album_id`.** Les pochettes (`data/covers/{album_id}.jpg`), les vecteurs CLIP et les images générées (`{album_id}_s{graine}.png`) sont indexés par album. Pour des singles, un album = un titre, mais toute jointure avec la table se fait sur `album_id`, jamais sur `id`.
- Scripts numérotés, graine fixée : n'importe qui dans l'équipe peut reconstruire le dataset de zéro.

### 3.9 Formats des fichiers échangés

Chaque fichier de vecteurs vient **avec ses identifiants**, dans le même ordre : on peut changer d'entrée sans désaligner les paires.

| Fichier | Écrit par | Format | Lu par |
|---|---|---|---|
| `data/features/clip_covers.npz` | `src/features/extract_clip.py` | `ids` (N,), `embeds` (N, 1024) float32 **bruts, non normalisés**, `sha1` (N,). Un seul fichier pour toutes les pochettes, **sans découpage** : le split vient de `singles.parquet` ou de `data/ids/`. Lecture : `load()` → `{album_id: vecteur}` | traducteur (cibles), `generate.py --clip_npz` (test oracle), `fake_preds.py` |
| `data/features/{mert330,mert95}/{album_id}.npz` + `info.json` | `src/features/extract_mert.py` | un fichier par morceau, float16 : `excerpts` (K, 6, couches, dim), K extraits de 30 s = 6 fenêtres de 5 s, moyennes temporelles par couche, **l'extrait 0 est centré** (val/test), les autres servent d'augmentation ; `track` (couches, dim), moyenne sur le morceau entier ; `starts_s`, `duration_s`. **Sans découpage** : `load(dossier, data/ids/{split}.txt)` empile les vecteurs d'un ensemble | traducteur (entrées) |
| `data/features/{clap,librosa,genre}/…` | `extract_clap.py`… | à aligner sur le format MERT | traducteur (entrées) |
| **`outputs/{exp}/{split}.npy` + `{split}_ids.txt`** | **traducteur** (`train.py`), `fake_preds.py` | (N, 1024) float32, vecteurs CLIP **prédits, à la même échelle que `embeds`** (non normalisés), identifiants = `album_id` | `generate.py --exp_dir`, `eval/` |
| `outputs/{exp}/images/{album_id}_s{graine}.png` + `generation.json` | `generate.py` | une image par vecteur et par graine ; réglages et images signalées NSFW | `eval/`, slides |

Le format des **prédictions du traducteur** est celui qui relie les deux moitiés du projet : ne pas en changer sans prévenir.

### 3.10 Contrôles avant d'entraîner

- [ ] Entonnoir de filtrage chiffré à chaque étape.
- [ ] 50 paires tirées au hasard : écouter le son, regarder la pochette.
- [ ] Aucun artiste commun entre train, val et test.
- [ ] Distribution des genres comparable dans les trois ensembles.
- [ ] Même nombre de lignes dans chaque `.npy` et chaque `_ids.txt`.
- [ ] Chaque `album_id` du split a son vecteur dans `clip_covers.npz`.

### 3.11 Statistiques à présenter

- Nombre de paires et d'artistes à chaque étape du filtrage (entonnoir).
- Distribution des genres, des licences, des années et des durées.
- Couleurs dominantes, luminosité et saturation des pochettes **par genre**.
- UMAP des vecteurs CLIP des pochettes, coloré par genre.
- UMAP des vecteurs MERT, coloré par genre.
- Corrélation entre la similarité des sons et la similarité des pochettes.

### 3.12 Droits

- 78 % des morceaux sont sous licence CC BY-NC-ND, et la licence des pochettes n'est pas précisée.
- Les conditions de l'API Jamendo limitent la mise en cache et l'accès hors ligne.
- Le dépôt **ne contient ni audio ni pochettes** : seulement le code, les identifiants Jamendo et les vecteurs calculés.
- **À faire** : demander l'accord de Jamendo avant de télécharger en masse.
- **Solution de repli** : l'audio de [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset) (55 000 titres, chantés ou non) est distribué par le MTG pour la recherche, avec un script de téléchargement. Seules les pochettes resteraient à récupérer via l'API, ce qui est beaucoup plus léger. Mais ce sont surtout des titres d'albums, pas des singles : utile pour le pré-entraînement prévu dans les risques (section 7).

---

## 4. Évaluation

### 4.1 Baselines

| Baseline | Ce qu'elle mesure |
|---|---|
| Pochette aléatoire du train | Plancher |
| Vecteur CLIP moyen | La « pochette moyenne » |
| **Genre seul** : prompt texte « album cover, {genre} » dans Stable Diffusion | L'apport de l'audio au-delà du genre. **C'est la baseline principale.** |
| Plus proche voisin : la pochette du train dont le son MERT est le plus proche | Récupérer une pochette au lieu d'en générer une |

### 4.2 Entrées testées et ablations

**Principe** : on garde toute la chaîne identique (split, cibles CLIP, perte, générateur, métriques) et on ne change que **la représentation de la musique** donnée au traducteur. Toute différence de résultat vient alors de cette entrée.

#### Entrées comparées, de la plus pauvre à la plus riche

| Entrée | Ce que c'est | Taille | Adaptation du traducteur | Question |
|---|---|---|---|---|
| **Genre** | Pas d'audio : vecteur multi-hot des macro-genres (3.4) | 10 à 15 | Pas de fenêtres : on garde seulement le MLP final | Le genre suffit-il, avec exactement la même chaîne ? |
| **Descripteurs librosa** | Par fenêtre de 5 s : tempo, énergie (RMS), centroïde et contraste spectral, chroma, 13 MFCC moyens | ≈ 40 par fenêtre | La moyenne des couches est remplacée par une projection linéaire | Des mesures faites à la main suffisent-elles ? Proche de l'approche de Marien et al. 2022 |
| **CLAP** `laion/larger_clap_music`, encodeur audio seul | Encodeur entraîné face à des descriptions textuelles | 512 par fenêtre | Idem librosa | Une représentation organisée par le texte est-elle utile ? Teste l'objection de l'enseignant |
| **MERT-95M** | MERT, version légère | 13 couches × 768 par fenêtre | Aucune | La taille de l'encodeur compte-t-elle ? |
| **MERT-330M** | Entrée de référence | 25 couches × 1024 par fenêtre | Aucune | — |

Deux comparaisons « genre » coexistent, et ne répondent pas à la même question :
- la **baseline texte** (4.1), « album cover, {genre} » dans Stable Diffusion, compare à la solution la plus simple qu'on puisse imaginer ;
- l'**entrée genre** passe par le même traducteur et la même perte que MERT : elle isole l'apport de l'audio, toutes choses égales par ailleurs.

#### Ablations internes à MERT-330M

- Une seule couche (chaque couche testée séparément) ou toutes les couches pondérées.
- Une fenêtre de 5 s, les 30 s, ou la moyenne sur le morceau entier (3.6).
- Avec ou sans les 3 extraits d'augmentation en entraînement.
- Courbe d'apprentissage avec 1 000, 2 500, 5 000 et 10 000 paires.

En extension seulement : MERT affiné (2.5, point 3), comme ligne supplémentaire du tableau.

#### Règles pour que la comparaison soit valable

- Même perte (InfoNCE + MSE) pour **toutes** les entrées. Sinon, deux choses changent à la fois et on ne sait plus laquelle explique la différence.
- Même budget de réglage des hyperparamètres pour chaque entrée, sur la validation.
- **3 graines par configuration**, résultats donnés en moyenne ± écart-type. Avec quelques milliers de paires, la variance d'un entraînement à l'autre peut être du même ordre que l'écart entre deux entrées.

### 4.3 Métriques

| Métrique | Sur quoi | Question |
|---|---|---|
| **Recall@1/5/10**, rang médian | vecteur prédit face aux vraies pochettes du test | Le son permet-il de retrouver **sa** pochette ? |
| Similarité cosinus CLIP | image générée et vraie pochette, comparée à une pochette au hasard | L'image générée ressemble-t-elle à la vraie ? |
| KID | images générées et pochettes réelles | Les images ressemblent-elles à des pochettes ? |
| Précision du genre | classification zéro-shot CLIP de l'image générée | Le genre se lit-il sur l'image ? |
| **Test humain** | un son, 4 pochettes générées : laquelle va avec ? | Les gens perçoivent-ils le lien ? |

Le test humain se fait avec les camarades, une vingtaine de personnes, et peut avoir lieu pendant la soutenance.

---

## 5. Organisation du dépôt

```
cover-from-sound/
├── PLAN.md
├── README.md
├── data/                    # ignoré par git, sauf ids/ et genre_map.csv
│   ├── genre_map.csv        # tags Jamendo → macro-genres
│   ├── singles.parquet      # table de référence (3.8)
│   ├── ids/                 # train.txt, val.txt, test.txt, human_eval.txt
│   └── features/            # clip_covers.npz + {mert330,mert95,…}/{album_id}.npz
├── src/
│   ├── dataset/
│   │   ├── 01_filter_singles.py # JamendoMaxCaps → liste de singles
│   │   ├── 02_download.py       # audio + pochette, lent, avec reprise
│   │   ├── 03_clean.py          # doublons, placeholders, NSFW, plafond par artiste, flags
│   │   ├── 04_genres.py         # regroupement en macro-genres, multi-hot
│   │   ├── 05_split.py          # split par artiste stratifié par genre + vérifications
│   │   └── 06_segments.py       # choix des extraits de 30 s, rééchantillonnage
│   ├── features/
│   │   ├── extract_mert.py      # 330M et 95M : 3 extraits de 30 s (6 × 5 s) + morceau entier, un .npz par album
│   │   ├── extract_clap.py
│   │   ├── extract_librosa.py
│   │   └── extract_clip.py      # pochettes → clip_covers.npz (encodeur d'IP-Adapter, float32)
│   ├── model/translator.py
│   ├── train.py                 # écrit outputs/{exp}/{split}.npy + {split}_ids.txt
│   ├── generation/
│   │   ├── generate.py          # vecteur → IP-Adapter + SD1.5 → images
│   │   └── fake_preds.py        # fausses prédictions pour tester la génération
│   └── eval/
│       ├── retrieval.py
│       └── image_metrics.py
├── notebooks/
│   ├── 01_data_stats.ipynb
│   └── 02_results.ipynb
└── slides/
```

---

## 6. Planning

Soutenance le **mercredi 13 janvier 2027** à 14 h. Les dates de séances sont à ajuster selon votre calendrier.

| Semaine | Objectif | Livrable |
|---|---|---|
| **9 → 15 déc.** | Filtrer JamendoMaxCaps. **Pilote de 500 paires.** Écrire à Jamendo. Chaîne complète sur le pilote : MERT → traducteur → SD. | Une première pochette générée, même mauvaise |
| **16 → 22 déc.** | Dataset complet, genres, nettoyage et split par artiste. Contrôles de la section 3.10. Pré-calcul de **toutes** les entrées (MERT 330M et 95M, CLAP, librosa, genre) et de CLIP, avant de supprimer l'audio. Notebook de statistiques. | Partie « données » de la soutenance |
| **23 déc. → 5 jan.** | Entraînement du traducteur. Baselines. Comparaison des entrées, puis ablations internes à MERT (couches, fenêtres, augmentation). 3 graines par configuration. | Tableau des résultats |
| **6 → 12 jan.** | Génération des démos, test humain, figures, slides, répétition. Extension (prior) seulement si tout le reste est prêt. | Slides et exemples audio + image |
| **13 jan.** | Soutenance | — |

### Correspondance avec les parties de la soutenance

| Partie demandée | Contenu |
|---|---|
| 1. Tâche | Schéma de la section 2, exemple sonore avec sa vraie pochette |
| 2. Modèle | Traducteur, coûts, ce qui est gelé ou entraîné |
| 3. Données | Entonnoir de filtrage, couleurs par genre, UMAP |
| 4. Évaluation | Recall@K face aux baselines, ablations, son → pochette générée → vraie pochette |
| 5. Conclusions | Limites et pistes d'amélioration |

---

## 7. Risques

| Risque | Parade |
|---|---|
| Trop peu de singles après nettoyage | Pré-entraîner sur les titres d'albums, puis affiner et évaluer sur les singles |
| Jamendo bloque ou refuse le téléchargement en masse | Pilote d'abord, requêtes lentes et identifiées ; sinon se limiter à ce qui a été obtenu, ou passer à MSD-I |
| Le lien entre son et pochette est trop faible | C'est un résultat en soi : la comparaison avec la baseline « genre seul » le mesure |
| Pochettes génériques, « moyennes » | InfoNCE, puis prior de diffusion en extension |
| Surapprentissage | Traducteur petit, dropout, split par artiste, courbe d'apprentissage |
| Images inappropriées en démo | Filtre NSFW sur les données et sur les sorties, choix manuel des exemples présentés |

---

## 8. Décisions encore ouvertes

- [ ] Accord de Jamendo pour le téléchargement en masse.
- [ ] MERT-95M d'abord pour itérer vite, ou directement 330M ?
- [ ] Machine GPU utilisée et place disque disponible (environ 25 Go pour 10 000 paires audio, ou bien supprimer l'audio après extraction).
- [ ] Faire valider le sujet par l'enseignant : la sortie est une image, et le dataset est construit par nos soins.
- [ ] Proportion de titres sans tag de genre, et liste définitive des macro-genres.
- [ ] Garder l'audio après extraction (nécessaire pour MERT affiné), ou le supprimer pour gagner de la place.
- [ ] Si Jamendo refuse : passer à l'audio de MTG-Jamendo (3.12) ?

---

## Références

- MERT : Li et al., 2023, [arXiv:2306.00107](https://arxiv.org/abs/2306.00107)
- IP-Adapter : Ye et al., 2023, [arXiv:2308.06721](https://arxiv.org/abs/2308.06721)
- CLAP : Wu et al., 2023, [arXiv:2211.06687](https://arxiv.org/abs/2211.06687)
- JamendoMaxCaps : [arXiv:2502.07461](https://arxiv.org/abs/2502.07461)
- MTG-Jamendo : Bogdanov et al., 2019, [GitHub](https://github.com/MTG/mtg-jamendo-dataset)
- MSD-I : Oramas et al., TISMIR 2018, [Zenodo](https://zenodo.org/records/1240485)
- SonicDiffusion : Biner et al., 2024, [arXiv:2405.00878](https://arxiv.org/abs/2405.00878)
- Audio-guided Album Cover Art Generation : Marien et al., 2022, [arXiv:2207.07162](https://arxiv.org/abs/2207.07162)
- Music2P : [arXiv:2408.01651](https://arxiv.org/abs/2408.01651)
