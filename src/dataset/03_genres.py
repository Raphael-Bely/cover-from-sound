"""Étape 5 : regrouper les ~218 tags de genre Jamendo en une douzaine de macro-genres.

Fonctionnement en deux temps :
  1er lancement : crée data/genre_map.csv avec TOUS les tags observés, leur nombre de titres
                  et une proposition de macro-genre (colonne `macro`, vide si inconnu).
                  -> on relit et on corrige ce fichier à la main (c'est lui qui fait foi).
  lancements suivants : relit genre_map.csv (sans l'écraser) et l'applique.

Entrée  : data/metadata/singles_candidates.parquet  (étape 3)
Sorties : data/genre_map.csv            (versionné dans git)
          data/metadata/singles.parquet (table de référence, titres sans genre retirés)

Usage :  python src/dataset/03_genres.py
"""
import os
from collections import Counter

import pandas as pd
from dotenv import load_dotenv

load_dotenv()
DATA_DIR = os.environ.get("DATA_DIR", "./data")
IN = os.path.join(DATA_DIR, "metadata", "singles_candidates.parquet")
MAP = os.path.join(DATA_DIR, "genre_map.csv")
OUT = os.path.join(DATA_DIR, "metadata", "singles.parquet")

# Proposition de départ. "electronic" est séparé en trois familles car il couvre ~30 % des titres.
PROPOSAL = {
    "electronic_dance": ["house", "techno", "trance", "edm", "dance", "deephouse", "dubstep",
                         "drumnbass", "dnb", "electrohouse", "hardstyle", "eurodance", "disco",
                         "progressivehouse", "techhouse", "bigbeat", "breakbeat", "jungle",
                         "minimal", "club", "futurebass", "electroswing", "hardcore", "gabber"],
    "electronic":       ["electronic", "electronica", "idm", "glitch", "8bit", "chiptune",
                         "synthwave", "retrowave", "electro", "synthpop", "electropop",
                         "industrial", "darkwave", "vaporwave", "bitpop"],
    "ambient_chill":    ["ambient", "chillout", "downtempo", "lounge", "newage", "triphop",
                         "darkambient", "drone", "chill", "chillwave", "relaxation", "meditation",
                         "easylistening", "spacemusic"],
    "soundtrack":       ["filmscore", "soundtrack", "cinematic", "epic", "trailer", "videogame",
                         "gamemusic", "score", "orchestral"],
    "classical":        ["classical", "baroque", "romantic", "contemporary", "chambermusic",
                         "opera", "symphonic", "neoclassical", "modernclassical", "piano"],
    "rock":             ["rock", "indie", "alternative", "punk", "grunge", "postrock", "garage",
                         "hardrock", "progressive", "progressiverock", "psychedelic", "surf",
                         "shoegaze", "stonerrock", "poprock", "rocknroll", "mathrock"],
    "metal":            ["metal", "heavymetal", "deathmetal", "blackmetal", "doom", "thrash",
                         "metalcore", "numetal", "powermetal", "progressivemetal", "djent"],
    "hiphop":           ["hiphop", "rap", "trap", "lofi", "boombap", "grime", "beat", "beats"],
    "pop":              ["pop", "indiepop", "kpop", "jpop", "dreampop", "teenpop"],
    "jazz_blues_funk":  ["jazz", "blues", "funk", "soul", "rnb", "swing", "bossanova",
                         "acidjazz", "fusion", "bigband", "smoothjazz", "jazzfunk", "nujazz"],
    "world_folk":       ["world", "folk", "latin", "reggae", "dub", "african", "celtic",
                         "oriental", "flamenco", "country", "acoustic", "ethnic", "bluegrass",
                         "tango", "salsa", "reggaeton", "ska", "balkan", "indian", "asian",
                         "arabic", "medieval", "singersongwriter"],
    "corporate":        ["corporate", "background", "commercial", "motivational", "advertising",
                         "inspirational", "children", "kids", "happy", "uplifting"],
    "experimental":     ["experimental", "noise", "avantgarde", "fieldrecording", "soundscape",
                         "musiqueconcrete", "sounddesign", "abstract"],
}
# Ajouts après le 1er lancement : les tags non couverts les plus fréquents
ADDED = {
    "corporate":        ["production", "musicbed", "loop", "intro", "kidsquirky"],
    "rock":             ["alternativerock", "bluesrock", "indierock", "classicrock", "electrorock",
                         "gothic", "artrock", "psychedelicrock", "electropunk", "stoner"],
    "hiphop":           ["chillhop", "gangstarap", "alternativehiphop"],
    "electronic_dance": ["acidhouse", "psytrance", "tropicalhouse"],
    "jazz_blues_funk":  ["jazzfusion", "electrofunk", "freejazz", "latinjazz"],
    "classical":        ["waltz", "contemporarypiano", "chamber"],
    "world_folk":       ["tribal", "dancehall", "chansonfrancaise"],
    "pop":              ["newwave", "alternativepop", "christian"],
    "ambient_chill":    ["ambientdub"],
    "electronic":       ["indietronica", "ebm"],
    "metal":            ["doommetal", "industrialmetal", "alternativemetal"],
}
TAG2MACRO = {tag: macro for d in (PROPOSAL, ADDED) for macro, tags in d.items() for tag in tags}

# Pour les tags restants : proposition par mot-clé contenu dans le tag (l'ordre compte :
# "industrialmetal" doit tomber dans metal avant electronic, "jazzrock" dans jazz avant rock…)
KEYWORDS = [("metal", "metal"), ("jazz", "jazz_blues_funk"), ("blues", "jazz_blues_funk"),
            ("funk", "jazz_blues_funk"), ("soul", "jazz_blues_funk"), ("rock", "rock"),
            ("punk", "rock"), ("hiphop", "hiphop"), ("rap", "hiphop"), ("house", "electronic_dance"),
            ("techno", "electronic_dance"), ("trance", "electronic_dance"), ("step", "electronic_dance"),
            ("ambient", "ambient_chill"), ("chill", "ambient_chill"), ("classical", "classical"),
            ("folk", "world_folk"), ("reggae", "world_folk"), ("latin", "world_folk"),
            ("pop", "pop"), ("electro", "electronic"), ("synth", "electronic")]


def propose(tag):
    if tag in TAG2MACRO:
        return TAG2MACRO[tag]
    return next((m for k, m in KEYWORDS if k in tag), "")

df = pd.read_parquet(IN)
tag_counts = Counter(df.genres.explode().dropna())

# 1. Création (une seule fois) ou lecture de la table de correspondance
if not os.path.exists(MAP):
    pd.DataFrame(
        [(t, propose(t), n) for t, n in tag_counts.most_common()],
        columns=["tag", "macro", "n_titres"],
    ).to_csv(MAP, index=False)
    print(f"Créé : {MAP}  -> à relire et compléter (colonne `macro`)")
gmap = pd.read_csv(MAP, keep_default_na=False)
tag2macro = {t: m for t, m in zip(gmap.tag, gmap.macro) if m}

# 2. Couverture de la table
unmapped = {t: n for t, n in tag_counts.items() if t not in tag2macro}
n_tags_total = sum(tag_counts.values())
print(f"Tags associés à un macro-genre : {len(tag2macro)} / {len(tag_counts)} "
      f"({100 * (1 - sum(unmapped.values()) / n_tags_total):.1f} % des occurrences)")
print(f"Tags sans macro-genre ({len(unmapped)}, tous) :", dict(Counter(unmapped).most_common()))


# 3. Macro-genres de chaque titre, et genre principal
def macros_of(tags):
    """Liste des macro-genres d'un titre, sans doublon, dans l'ordre des tags."""
    return list(dict.fromkeys(tag2macro[t] for t in tags if t in tag2macro))


def main_genre(tags):
    """Le macro-genre le plus représenté parmi les tags du titre.
    Égalité -> le premier dans l'ordre des tags. "electronic" (fourre-tout) ne gagne
    que s'il n'y a rien d'autre."""
    ms = [tag2macro[t] for t in tags if t in tag2macro]
    if not ms:
        return None
    counts = Counter(ms)
    order = list(dict.fromkeys(ms))
    candidates = [m for m in order if m != "electronic"] or order
    return max(candidates, key=lambda m: (counts[m], -order.index(m)))


df["genres_macro"] = df.genres.map(macros_of)
df["genre_main"] = df.genres.map(main_genre)

n_before = len(df)
df = df[df.genre_main.notna()].reset_index(drop=True)   # décision : on retire les titres sans genre
df.to_parquet(OUT, index=False)
print(f"\nTitres sans genre retirés : {n_before - len(df):,}  ->  {len(df):,} titres")
print(f"Sauvegardé : {OUT}")

# 4. Statistiques
print("\nGenre principal (nb de titres, %) :")
vc = df.genre_main.value_counts()
for m, n in vc.items():
    print(f"  {m:<18} {n:>6,}  {100 * n / len(df):5.1f} %")
print("Nombre de macro-genres par titre :",
      df.genres_macro.str.len().value_counts().sort_index().to_dict())
print("\nExemples (tags bruts -> macro-genres -> principal) :")
for _, r in df.sample(12, random_state=0).iterrows():
    print(f"  {list(r.genres)} -> {r.genres_macro} -> {r.genre_main}")