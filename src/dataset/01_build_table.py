"""Étape 2 : télécharger toutes les métadonnées et en faire UNE table propre.

- Télécharge les ~1 170 fichiers YYYY-MM-DD.jsonl (≈ 5 Go, reprise automatique si coupure).
- Retire le champ `waveform` (lourd et inutile pour nous).
- Déplie `musicinfo` en colonnes simples.
- Dédoublonne par `id`.
- Sauvegarde data/metadata/tracks_raw.parquet et affiche des statistiques.

Usage :  python src/dataset/01_build_table.py
"""
import glob
import json
import os

import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from tqdm import tqdm

load_dotenv()
DATA_DIR = os.environ.get("DATA_DIR", "./data")
RAW_DIR = os.path.join(DATA_DIR, "raw_metadata")
OUT = os.path.join(DATA_DIR, "metadata", "tracks_raw.parquet")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

# 1. Téléchargement : seulement les fichiers datés (pas final_caption30sec.jsonl, ni l'audio)
snapshot_download("amaai-lab/JamendoMaxCaps", repo_type="dataset", local_dir=RAW_DIR,
                  allow_patterns=["20[0-9][0-9]-*.jsonl"], max_workers=8)
files = sorted(glob.glob(os.path.join(RAW_DIR, "20*.jsonl")))
print(f"{len(files)} fichiers téléchargés")


# 2. Lecture : on ne garde que les champs utiles, à plat
def to_row(r):
    mi = r.get("musicinfo") or {}
    tags = mi.get("tags") or {}
    return {
        "id": str(r["id"]),
        "name": r.get("name"),
        "duration": r.get("duration"),
        "artist_id": str(r.get("artist_id")),
        "artist_name": r.get("artist_name"),
        "album_id": str(r.get("album_id")),
        "album_name": r.get("album_name"),
        "position": r.get("position"),
        "releasedate": r.get("releasedate"),
        "license_ccurl": r.get("license_ccurl"),
        "album_image": r.get("album_image"),
        "image": r.get("image"),
        "audiodownload": r.get("audiodownload"),
        "audiodownload_allowed": r.get("audiodownload_allowed"),
        "genres": tags.get("genres") or [],
        "instruments": tags.get("instruments") or [],
        "vartags": tags.get("vartags") or [],
        "speed": mi.get("speed"),
        "vocalinstrumental": mi.get("vocalinstrumental"),
        "acousticelectric": mi.get("acousticelectric"),
    }


rows = []
for f in tqdm(files, desc="lecture"):
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(to_row(json.loads(line)))
df = pd.DataFrame(rows)
n_total = len(df)

# 3. Dédoublonnage par identifiant de titre
df = df.drop_duplicates(subset="id", keep="first").reset_index(drop=True)
df.to_parquet(OUT, index=False)
print(f"\nLignes lues : {n_total:,}  ->  titres uniques : {len(df):,} "
      f"({100 * (1 - len(df) / n_total):.0f} % de doublons)")
print(f"Sauvegardé : {OUT}")

# 4. Statistiques pour décider des filtres de l'étape 3
pct = lambda s: (100 * s.value_counts(dropna=False, normalize=True)).round(1).to_dict()
print(f"\nArtistes : {df.artist_id.nunique():,}   Albums : {df.album_id.nunique():,}")
print("vocalinstrumental :", pct(df.vocalinstrumental))
print("audiodownload_allowed :", pct(df.audiodownload_allowed))
print("Titres sans aucun genre :", f"{100 * (df.genres.str.len() == 0).mean():.1f} %")
print("Licences (top 5, %) :", dict(list(pct(df.license_ccurl.str.extract(r"licenses/([^/]+)")[0]).items())[:5]))
print("Titres par année de sortie :", df.releasedate.str[:4].value_counts().sort_index().to_dict())
print("Durée (s) : médiane", df.duration.median(), "| < 45 s :",
      f"{100 * (df.duration < 45).mean():.1f} %")

# Nombre de titres par album, calculé APRÈS dédoublonnage
per_album = df.groupby("album_id").size()
print("Albums selon leur nombre de titres dans le dataset (nb de titres : nb d'albums) :",
      per_album.value_counts().sort_index().head(10).to_dict())
same_name = df.name.str.strip().str.lower() == df.album_name.str.strip().str.lower()
print(f"Titres dont le nom = nom de l'album : {same_name.sum():,}")
print(f"Albums à 1 titre ET nom identique : "
      f"{(same_name & df.album_id.map(per_album).eq(1)).sum():,}")