"""Étape 6 (pilote) et 10 (complet) : télécharger l'audio et la pochette de chaque single.

Fichiers écrits (clé = album_id, comme dans le reste du dépôt) :
    data/covers/{album_id}.jpg       pochette, demandée en 600 px
    data/audio/{album_id}.mp3        audio complet
    data/metadata/download_log.csv   une ligne par titre : succès, tailles, durée, erreur
    data/ids/pilot.txt               liste des titres du pilote (si --n)

Reprise : un fichier déjà présent n'est pas retéléchargé. On peut donc arrêter (Ctrl+C)
et relancer à tout moment. Les fichiers sont écrits en .part puis renommés : un fichier
présent est toujours complet.

Politesse envers les serveurs : requêtes espacées (--pause), nouvelles tentatives
espacées en cas d'erreur 429/5xx, User-Agent qui identifie le projet.

Usage :
    python src/dataset/04_download.py --n 500              # pilote, équilibré par genre
    python src/dataset/04_download.py --all --workers 4    # tout (plus tard)
"""
import argparse
import csv
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import pandas as pd
import requests
from dotenv import load_dotenv
from PIL import Image
from tqdm import tqdm

load_dotenv()
DATA_DIR = os.environ.get("DATA_DIR", "./data")
TABLE = os.path.join(DATA_DIR, "metadata", "singles.parquet")
COVERS = os.path.join(DATA_DIR, "covers")
AUDIO = os.path.join(DATA_DIR, "audio")
LOG = os.path.join(DATA_DIR, "metadata", "download_log.csv")
PILOT_IDS = os.path.join(DATA_DIR, "ids", "pilot.txt")
HEADERS = {"User-Agent": "cover-from-sound/0.1 (academic project, ENSEIRB-MATMECA; "
                         "contact: tabeille001@bordeaux-inp.fr)"}
LOG_FIELDS = ["album_id", "genre_main", "cover_ok", "cover_w", "cover_h", "cover_kb",
              "cover_sha1", "audio_ok", "audio_mb", "seconds", "error"]

p = argparse.ArgumentParser()
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--n", type=int, help="taille du pilote (tirage équilibré par genre)")
g.add_argument("--all", action="store_true", help="tous les titres de singles.parquet")
p.add_argument("--cover_size", type=int, default=600)
p.add_argument("--pause", type=float, default=0.5, help="secondes entre deux requêtes, par worker")
p.add_argument("--workers", type=int, default=1, help="téléchargements en parallèle")
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

for d in (COVERS, AUDIO, os.path.dirname(PILOT_IDS), os.path.dirname(LOG)):
    os.makedirs(d, exist_ok=True)

# 1. Quels titres ?
df = pd.read_parquet(TABLE)
if args.n:
    # Tirage proportionnel à chaque genre principal, avec au moins 5 titres par genre :
    # le pilote doit montrer aussi les petits genres (metal, experimental…).
    frac = args.n / len(df)
    parts = [g.sample(min(len(g), max(5, round(frac * len(g)))), random_state=args.seed)
             for _, g in df.groupby("genre_main")]
    df = pd.concat(parts)
    with open(PILOT_IDS, "w") as f:
        f.write("\n".join(sorted(df.album_id)) + "\n")
    print(f"Pilote : {len(df)} titres -> {PILOT_IDS}")


def cover_url(url, size):
    """Remplace width=300 par la taille voulue dans le lien de la pochette."""
    u = urlparse(url)
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    q["width"] = str(size)
    return urlunparse(u._replace(query=urlencode(q)))


def is_mp3(path):
    """Vrai si le fichier commence comme un mp3 : balise ID3, ou directement une trame audio."""
    with open(path, "rb") as f:
        head = f.read(3)
    return head.startswith(b"ID3") or (len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0)


def fetch(session, url, path, kind):
    """Télécharge url vers path (via un .part). Réessaie 3 fois en cas d'erreur serveur.

    Le serveur audio de Jamendo annonce ses mp3 comme `text/html` : on ne se fie donc pas
    au type annoncé, mais au contenu réel (en-tête du fichier pour l'audio, Pillow pour l'image).
    """
    part = path + ".part"
    for attempt in range(4):
        try:
            r = session.get(url, timeout=60, stream=True)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            with open(part, "wb") as f:
                for chunk in r.iter_content(1 << 16):
                    f.write(chunk)
            if kind == "audio" and not is_mp3(part):
                raise ValueError(f"pas un mp3 (type annoncé : {r.headers.get('Content-Type')})")
            if kind == "image":
                with Image.open(part) as im:
                    im.verify()
            os.replace(part, path)
            return
        except (requests.RequestException, ValueError, OSError) as e:
            if os.path.exists(part):
                os.remove(part)
            if attempt == 3 or not isinstance(e, requests.RequestException):
                raise
            time.sleep(5 * 2 ** attempt)   # 5 s, 10 s, 20 s


def process(row):
    session = requests.Session()
    session.headers.update(HEADERS)
    t0 = time.time()
    res = {"album_id": row.album_id, "genre_main": row.genre_main,
           "cover_ok": False, "audio_ok": False, "error": ""}
    cover = os.path.join(COVERS, f"{row.album_id}.jpg")
    audio = os.path.join(AUDIO, f"{row.album_id}.mp3")
    try:
        if not os.path.exists(cover):
            fetch(session, cover_url(row.album_image, args.cover_size), cover, "image")
            time.sleep(args.pause)
        with Image.open(cover) as im:
            res.update(cover_w=im.width, cover_h=im.height)
        with open(cover, "rb") as f:
            data = f.read()
        res.update(cover_ok=True, cover_kb=round(len(data) / 1024, 1),
                   cover_sha1=hashlib.sha1(data).hexdigest())

        if not os.path.exists(audio):
            fetch(session, row.audiodownload, audio, "audio")
            time.sleep(args.pause)
        res.update(audio_ok=True, audio_mb=round(os.path.getsize(audio) / 1e6, 2))
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"[:200]
    res["seconds"] = round(time.time() - t0, 2)
    return res


# 2. Téléchargement (le journal est complété au fur et à mesure)
new_log = not os.path.exists(LOG)
with open(LOG, "a", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
    if new_log:
        writer.writeheader()
    t_start = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(process, r) for r in df.itertuples()]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="téléchargement"):
            writer.writerow(fut.result())
            fh.flush()
    elapsed = time.time() - t_start

# 3. Bilan, sur les titres de cette exécution (dernière ligne du journal pour chacun)
log = pd.read_csv(LOG, dtype={"album_id": str}).drop_duplicates("album_id", keep="last")
log = log[log.album_id.isin(df.album_id)]
ok = log.cover_ok & log.audio_ok
print(f"\nRéussis : {ok.sum()} / {len(log)}   (pochette : {log.cover_ok.sum()}, audio : {log.audio_ok.sum()})")
if (~ok).any():
    print("Erreurs les plus fréquentes :", log.error[~ok].str[:60].value_counts().head(5).to_dict())
print(f"Durée totale : {elapsed / 60:.1f} min, soit {elapsed / len(log):.2f} s par titre")
print("Tailles des pochettes (largeur x hauteur : nb) :",
      (log.cover_w.astype("Int64").astype(str) + "x" + log.cover_h.astype("Int64").astype(str))
      .value_counts().head(5).to_dict())
print(f"Pochette : {log.cover_kb.mean():.0f} Ko en moyenne | audio : {log.audio_mb.mean():.1f} Mo en moyenne")
dup = log.cover_sha1.value_counts()
print(f"Pochettes identiques à une autre : {int(dup[dup > 1].sum())} "
      f"(fichier le plus répété : {int(dup.max()) if len(dup) else 0} fois)")

n_all = len(pd.read_parquet(TABLE))
print(f"\nProjection pour les {n_all:,} titres, au rythme de cette exécution ({args.workers} worker(s)) :"
      f" ~{n_all * elapsed / len(log) / 3600:.1f} h,"
      f" ~{n_all * (log.audio_mb.mean() + log.cover_kb.mean() / 1024) / 1000:.0f} Go")