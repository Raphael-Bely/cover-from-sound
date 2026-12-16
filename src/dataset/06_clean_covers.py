"""Étape 7b : retirer les pochettes unies et les doublons (une pochette gardée par groupe).

Ne supprime AUCUN fichier : écrit une table de décision, une ligne par titre.

À lancer APRÈS 05_cover_duplicates.py (qui calcule les groupes de quasi-doublons),
idéalement quand le téléchargement est terminé. Relancer les deux scripts suffit à tout mettre à jour.

Entrées : data/metadata/singles.parquet, download_log.csv, cover_hashes.parquet, data/covers/
Sorties : data/metadata/covers_clean.parquet  (album_id, cover_std, unie, doublon_retire, garde)
          data/reports/most_uniform.png       les 24 pochettes les plus unies, pour vérifier le seuil

Usage :  python src/dataset/06_clean_covers.py [--std_min 1.5]
"""
import argparse
import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from tqdm import tqdm

load_dotenv()
DATA_DIR = os.environ.get("DATA_DIR", "./data")
META = os.path.join(DATA_DIR, "metadata")
COVERS = os.path.join(DATA_DIR, "covers")
REPORTS = os.path.join(DATA_DIR, "reports")
STATS = os.path.join(META, "cover_stats.parquet")
OUT = os.path.join(META, "covers_clean.parquet")
SEED = 42

p = argparse.ArgumentParser()
p.add_argument("--std_min", type=float, default=1.5,
               help="écart-type des pixels (0-255) en dessous duquel une pochette est jugée unie")
args = p.parse_args()

singles = pd.read_parquet(os.path.join(META, "singles.parquet"))
funnel = [("Singles (étape 5)", len(singles))]

# 1. Titres entièrement téléchargés (pochette ET audio)
log = (pd.read_csv(os.path.join(META, "download_log.csv"), dtype={"album_id": str})
         .drop_duplicates("album_id", keep="last"))
ok_ids = set(log.album_id[log.cover_ok & log.audio_ok])
df = singles[singles.album_id.isin(ok_ids)].copy()
funnel.append(("Téléchargés (pochette + audio)", len(df)))

# 2. Pochettes unies : écart-type des pixels en niveaux de gris, sur une version 64×64.
#    Le pHash regroupe toutes les images unies, quelle que soit leur couleur : il faut les traiter à part.
stats = pd.read_parquet(STATS) if os.path.exists(STATS) else pd.DataFrame(columns=["album_id", "cover_std"])
todo = sorted(set(df.album_id) - set(stats.album_id))
new = []
for aid in tqdm(todo, desc="écart-type"):
    with Image.open(os.path.join(COVERS, f"{aid}.jpg")) as im:
        new.append((aid, float(np.asarray(im.convert("L").resize((64, 64))).std())))
stats = pd.concat([stats, pd.DataFrame(new, columns=["album_id", "cover_std"])], ignore_index=True)
stats["cover_std"] = stats.cover_std.astype(float)
stats.to_parquet(STATS, index=False)
df = df.merge(stats, on="album_id", how="left")
df["unie"] = df.cover_std < args.std_min
print("Pochettes par écart-type :",
      {f"< {t}": int((df.cover_std < t).sum()) for t in (2, 5, 8, 12, 20)})
funnel.append((f"Pochettes non unies (écart-type ≥ {args.std_min:g})", int((~df.unie).sum())))

# 3. Doublons : une pochette gardée au hasard (graine fixe) dans chaque groupe
hashes = pd.read_parquet(os.path.join(META, "cover_hashes.parquet"))[["album_id", "groupe"]]
missing = set(df.album_id) - set(hashes.album_id)
if missing:
    print(f"⚠️  {len(missing)} pochettes sans hachage : relancer d'abord 05_cover_duplicates.py")
df = df.merge(hashes, on="album_id", how="left")
candidates = df[~df.unie & df.groupe.notna()]
kept = set(candidates.sample(frac=1, random_state=SEED).drop_duplicates("groupe").album_id)
df["doublon_retire"] = ~df.unie & df.groupe.notna() & ~df.album_id.isin(kept)
df["garde"] = ~df.unie & ~df.doublon_retire & df.groupe.notna()
funnel.append(("Sans doublons (une pochette par groupe)", int(df.garde.sum())))

df[["album_id", "cover_std", "unie", "groupe", "doublon_retire", "garde"]].to_parquet(OUT, index=False)

print("\nEntonnoir :")
for label, n in funnel:
    print(f"  {label:<45} {n:>7,}")
print(f"\nSauvegardé : {OUT}")
print("Titres gardés par genre principal :",
      df[df.garde].genre_main.value_counts().to_dict())

# 4. Planche des pochettes les plus unies, pour vérifier le seuil à l'œil
low = df.nsmallest(24, "cover_std")
size, ncol = 140, 6
img = Image.new("RGB", (ncol * (size + 5), 4 * (size + 20)), "white")
draw = ImageDraw.Draw(img)
for k, r in enumerate(low.itertuples()):
    x, y = (k % ncol) * (size + 5), (k // ncol) * (size + 20)
    with Image.open(os.path.join(COVERS, f"{r.album_id}.jpg")) as im:
        img.paste(im.convert("RGB").resize((size, size)), (x, y))
    draw.text((x + 3, y + size + 3), f"std={r.cover_std:.1f}", fill="red" if r.unie else "black")
os.makedirs(REPORTS, exist_ok=True)
img.save(os.path.join(REPORTS, "most_uniform.png"))
print("Planche :", os.path.join(REPORTS, "most_uniform.png"))