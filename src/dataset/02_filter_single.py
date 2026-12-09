"""Étape 3 : filtrer les singles, en comptant ce qui reste après chaque règle.

Entrée  : data/metadata/tracks_raw.parquet   (étape 2)
Sortie  : data/metadata/singles_candidates.parquet
Affiche l'entonnoir de filtrage (figure de la soutenance) et quelques statistiques.

Usage :  python src/dataset/02_filter_singles.py
"""
import os
import re

import pandas as pd
from dotenv import load_dotenv

load_dotenv()
DATA_DIR = os.environ.get("DATA_DIR", "./data")
IN = os.path.join(DATA_DIR, "metadata", "tracks_raw.parquet")
OUT = os.path.join(DATA_DIR, "metadata", "singles_candidates.parquet")
MIN_DURATION = 45   # secondes : il faut pouvoir prendre 30 s sans l'intro
MAX_PER_ARTIST = 5  # pour qu'aucun artiste ne domine
SEED = 42

df = pd.read_parquet(IN)
funnel = [("Titres uniques (après dédoublonnage)", len(df))]


def step(label, mask):
    """Applique un filtre et note combien de titres il reste."""
    global df
    df = df[mask].copy()
    funnel.append((label, len(df)))


def norm(s):
    """Compare des noms sans tenir compte des majuscules ni des espaces en trop."""
    return re.sub(r"\s+", " ", str(s)).strip().casefold()


# Règle 1 : l'album ne contient qu'un seul titre (dans le dataset)
n_per_album = df.groupby("album_id")["id"].transform("size")
step("1. Album à un seul titre", n_per_album == 1)

# Règle 2 : le titre porte le même nom que l'album (vrai single)
step("2. Nom du titre = nom de l'album", df.name.map(norm) == df.album_name.map(norm))

# Règle 3 : téléchargement autorisé ET lien présent
step("3. Téléchargement autorisé", df.audiodownload_allowed.eq(True) & df.audiodownload.notna())

# Règle 4 : durée suffisante
step(f"4. Durée ≥ {MIN_DURATION} s", df.duration >= MIN_DURATION)

# Règle 5 : au plus N titres par artiste, tirés au hasard (graine fixe = reproductible)
df = (df.sample(frac=1, random_state=SEED)
        .groupby("artist_id", group_keys=False).head(MAX_PER_ARTIST)
        .sort_values("id"))
funnel.append((f"5. Au plus {MAX_PER_ARTIST} titres par artiste", len(df)))

# Pas encore un filtre : on regarde seulement combien de titres ont au moins un genre
df["has_genre"] = df.genres.str.len() > 0
funnel.append(("   (dont titres avec au moins un genre)", int(df.has_genre.sum())))

df.to_parquet(OUT, index=False)

# --- Affichage ---
print("Entonnoir de filtrage :")
for label, n in funnel:
    print(f"  {label:<45} {n:>9,}")
print(f"\nSauvegardé : {OUT}")

print(f"\nArtistes : {df.artist_id.nunique():,}")
print("Titres par artiste (nb de titres : nb d'artistes) :",
      df.artist_id.value_counts().value_counts().sort_index().to_dict())
print("Singles par année :", df.releasedate.str[:4].value_counts().sort_index().to_dict())
print("Genres les plus fréquents (tags bruts, top 25) :")
print("  ", df.genres.explode().value_counts().head(25).to_dict())
print("Nombre de tags de genre différents :", df.genres.explode().nunique())
print("\n10 singles au hasard :")
print(df.sample(10, random_state=SEED)[["id", "name", "artist_name", "duration", "genres"]]
        .to_string(index=False))