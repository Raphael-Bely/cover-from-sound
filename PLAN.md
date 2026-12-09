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
| MERT-330M, moyenne par fenêtre de 5 s et par couche, fp16 | 6 × 25 × 1024 × 2 o ≈ 0,3 Mo | ≈ 3 Go |
| CLIP ViT-H/14 de la pochette | 1024 × 4 o = 4 Ko | ≈ 40 Mo |

L'entraînement du traducteur se fait ensuite sur ces fichiers : quelques minutes par expérience sur GPU. Stable Diffusion ne sert qu'à l'évaluation et aux démos.

### 2.5 Extensions possibles, si le temps le permet

1. **Prior de diffusion** dans l'espace CLIP, à la place du MLP final. Il évite de prédire une « pochette moyenne » et permet plusieurs pochettes pour un même morceau.
2. **Affinage par la perte de diffusion** : propager le gradient à travers Stable Diffusion gelé jusqu'au traducteur. Plus lourd en mémoire.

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

### 3.3 Nettoyage

- Dédoublonner par `id` : environ 70 % des lignes sont répétées d'un fichier à l'autre.
- Plafonner à 5 titres par artiste, pour éviter que quelques producteurs de musique d'illustration dominent.
- Retirer les pochettes identiques ou quasi identiques (hachage perceptuel).
- Retirer les images NSFW (classifieur), et si possible les images par défaut ou générées par IA.
- Vérifier sur un échantillon, via l'API Jamendo, que l'album n'a vraiment qu'un titre. JamendoMaxCaps ne contient que les titres instrumentaux, et peut donc cacher des titres chantés.

### 3.4 Découpage

80 % / 10 % / 10 %, **séparé par artiste** : aucun artiste du test n'apparaît à l'entraînement. Sinon, le modèle reconnaît l'artiste au lieu d'écouter la musique.

### 3.5 Statistiques à présenter

- Nombre de paires et d'artistes à chaque étape du filtrage (entonnoir).
- Distribution des genres, des licences, des années et des durées.
- Couleurs dominantes, luminosité et saturation des pochettes **par genre**.
- UMAP des vecteurs CLIP des pochettes, coloré par genre.
- UMAP des vecteurs MERT, coloré par genre.
- Corrélation entre la similarité des sons et la similarité des pochettes.

### 3.6 Droits

- 78 % des morceaux sont sous licence CC BY-NC-ND, et la licence des pochettes n'est pas précisée.
- Les conditions de l'API Jamendo limitent la mise en cache et l'accès hors ligne.
- Le dépôt **ne contient ni audio ni pochettes** : seulement le code, les identifiants Jamendo et les vecteurs calculés.
- **À faire** : demander l'accord de Jamendo avant de télécharger en masse.

---

## 4. Évaluation

### 4.1 Baselines

| Baseline | Ce qu'elle mesure |
|---|---|
| Pochette aléatoire du train | Plancher |
| Vecteur CLIP moyen | La « pochette moyenne » |
| **Genre seul** : prompt texte « album cover, {genre} » dans Stable Diffusion | L'apport de l'audio au-delà du genre. **C'est la baseline principale.** |
| Plus proche voisin : la pochette du train dont le son MERT est le plus proche | Récupérer une pochette au lieu d'en générer une |

### 4.2 Ablations

- MERT-330M, MERT-95M ou CLAP (`laion/larger_clap_music`), avec le même traducteur.
- Une seule couche de MERT ou toutes les couches pondérées.
- Une fenêtre de 5 s ou les 30 s.
- Courbe d'apprentissage avec 1 000, 2 500, 5 000 et 10 000 paires.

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
├── data/                    # ignoré par git, sauf les listes d'identifiants
│   ├── ids/                 # train.txt, val.txt, test.txt
│   └── features/            # mert/*.npy, clip/*.npy
├── src/
│   ├── dataset/
│   │   ├── filter_singles.py    # JamendoMaxCaps → liste de singles
│   │   ├── download.py          # audio + pochette, lent, avec reprise
│   │   └── clean.py             # doublons, NSFW, plafond par artiste
│   ├── features/
│   │   ├── extract_mert.py
│   │   └── extract_clip.py
│   ├── model/translator.py
│   ├── train.py
│   ├── generate.py              # vecteur → IP-Adapter + SD1.5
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
| **16 → 22 déc.** | Dataset complet, nettoyage et split par artiste. Pré-calcul MERT et CLIP. Notebook de statistiques. | Partie « données » de la soutenance |
| **23 déc. → 5 jan.** | Entraînement du traducteur. Baselines. Ablations MERT / CLAP / couches / fenêtres. | Tableau des résultats |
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
