"""Étape 7a : repérer les pochettes en double et les pochettes par défaut (hachage perceptuel).

Ne supprime RIEN : calcule, regroupe et produit des planches d'images pour décider ensuite.

1. Calcule un hachage perceptuel (pHash, 64 bits) de chaque pochette téléchargée.
   Deux images visuellement proches ont des hachages proches, même si les fichiers diffèrent
   (compression, petite retouche). Les hachages déjà calculés sont gardés : relancer ne
   traite que les nouvelles pochettes (utile pendant que le téléchargement tourne).
2. Compare toutes les paires : distance de Hamming = nombre de bits différents (0 à 64).
3. Regroupe les pochettes à distance ≤ --seuil (groupes de quasi-doublons).
4. Écrit deux planches pour régler le seuil à l'œil :
     data/reports/pairs_by_distance.png  paires de pochettes à distance 0, 2, 4, … 12
     data/reports/largest_groups.png     les plus gros groupes (pochettes par défaut ?)

Sorties : data/metadata/cover_hashes.parquet (album_id, phash, groupe)
Usage :  python src/dataset/05_cover_duplicates.py [--seuil 6]
"""
import argparse
import glob
import os

import imagehash
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from tqdm import tqdm

load_dotenv()
DATA_DIR = os.environ.get("DATA_DIR", "./data")
COVERS = os.path.join(DATA_DIR, "covers")
META = os.path.join(DATA_DIR, "metadata")
REPORTS = os.path.join(DATA_DIR, "reports")
HASHES = os.path.join(META, "cover_hashes.parquet")
os.makedirs(REPORTS, exist_ok=True)

p = argparse.ArgumentParser()
p.add_argument("--seuil", type=int, default=6, help="distance max pour être quasi-doublons")
args = p.parse_args()

# 1. Hachages (incrémental)
known = pd.read_parquet(HASHES)[["album_id", "phash"]] if os.path.exists(HASHES) \
    else pd.DataFrame(columns=["album_id", "phash"])
files = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(COVERS, "*.jpg"))}
todo = sorted(set(files) - set(known.album_id))
new = []
for aid in tqdm(todo, desc="hachage"):
    with Image.open(files[aid]) as im:
        new.append((aid, str(imagehash.phash(im))))      # 16 caractères hexadécimaux
df = pd.concat([known, pd.DataFrame(new, columns=["album_id", "phash"])], ignore_index=True)
df = df[df.album_id.isin(files)].reset_index(drop=True)   # oublie les pochettes supprimées
print(f"{len(df):,} pochettes ({len(new):,} nouvelles)")

# 2. Distances entre toutes les paires (sur 64 bits, avec une table de comptage de bits)
H = np.array([int(h, 16) for h in df.phash], dtype=np.uint64)
POPCOUNT16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)


def hamming(x):
    return sum(POPCOUNT16[(x >> np.uint64(s)) & np.uint64(0xFFFF)].astype(np.int16)
               for s in (0, 16, 32, 48))


MAX_D = 12   # on garde les paires jusqu'à 12 pour les planches, au-delà ce sont des images différentes
pairs = []
for i in tqdm(range(len(H) - 1), desc="comparaison"):
    d = hamming(H[i] ^ H[i + 1:])
    for j in np.nonzero(d <= MAX_D)[0]:
        pairs.append((i, i + 1 + j, int(d[j])))
pairs = pd.DataFrame(pairs, columns=["i", "j", "d"])
print("Nombre de paires par distance :", pairs.d.value_counts().sort_index().to_dict())

# 3. Groupes de quasi-doublons (union-find sur les paires à distance ≤ seuil)
parent = list(range(len(df)))


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


for i, j in pairs.loc[pairs.d <= args.seuil, ["i", "j"]].itertuples(index=False):
    parent[find(i)] = find(j)
df["groupe"] = [find(i) for i in range(len(df))]
df.to_parquet(HASHES, index=False)

singles = pd.read_parquet(os.path.join(META, "singles.parquet"))[["album_id", "artist_id", "genre_main"]]
df = df.merge(singles, on="album_id", how="left")
size = df.groupby("groupe").album_id.transform("size")
dups = df[size > 1]
groups = (dups.groupby("groupe")
              .agg(n=("album_id", "size"), artistes=("artist_id", "nunique"),
                   genres=("genre_main", lambda g: dict(g.value_counts().head(3))))
              .sort_values("n", ascending=False))
print(f"\nAvec un seuil de {args.seuil} : {len(groups):,} groupes de quasi-doublons, "
      f"{len(dups):,} pochettes concernées ({100 * len(dups) / len(df):.1f} %)")
print("  dont groupes d'un seul artiste (série d'un même artiste) :", int((groups.artistes == 1).sum()))
print("  dont groupes de plusieurs artistes (modèle ou pochette par défaut ?) :",
      int((groups.artistes > 1).sum()))
print("\n10 plus gros groupes :")
print(groups.head(10).to_string())


# 4. Planches d'images
def thumb(aid, size=150):
    with Image.open(files[aid]) as im:
        return im.convert("RGB").resize((size, size))


def sheet(rows, path, size=150):
    """rows : liste de (texte, [album_id, ...]) ; une ligne d'images par entrée."""
    ncol = max(len(ids) for _, ids in rows)
    W, Hh = 170 + ncol * (size + 5), len(rows) * (size + 10)
    img = Image.new("RGB", (W, Hh), "white")
    draw = ImageDraw.Draw(img)
    for r, (label, ids) in enumerate(rows):
        y = r * (size + 10)
        draw.text((5, y + size // 2 - 10), label, fill="black")
        for c, aid in enumerate(ids):
            img.paste(thumb(aid, size), (170 + c * (size + 5), y))
    img.save(path)
    print("Planche :", path)


rng = np.random.default_rng(0)
rows = []
for d in range(0, MAX_D + 1, 2):
    sub = pairs[pairs.d == d]
    for k in rng.choice(len(sub), size=min(3, len(sub)), replace=False) if len(sub) else []:
        i, j = sub.iloc[k][["i", "j"]]
        rows.append((f"distance {d}", [df.album_id[i], df.album_id[j]]))
if rows:
    sheet(rows, os.path.join(REPORTS, "pairs_by_distance.png"))

rows = []
for g, r in groups.head(15).iterrows():
    ids = df.album_id[df.groupe == g].tolist()[:6]
    rows.append((f"n={r.n}, {r.artistes} artiste(s)", ids))
if rows:
    sheet(rows, os.path.join(REPORTS, "largest_groups.png"))