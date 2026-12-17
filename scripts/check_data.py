"""Faire le point sur les données : qu'est-ce qui est téléchargé, nettoyé, vectorisé ?

Ne modifie rien. Compare, titre par titre (album_id) :
    data/metadata/singles.parquet        les titres visés
    data/metadata/download_log.csv       le résultat de 04_download.py
    data/covers/*.jpg, data/audio/*.mp3  les fichiers réellement présents
    data/metadata/covers_clean.parquet   le tri de 06_clean_covers.py (colonne garde)
    data/metadata/cover_flags.parquet    les signalements de 07_flag_covers.py
    data/features/clip_covers.npz        les vecteurs CLIP
    data/features/{mert330,mert95}/      les vecteurs MERT

et dit, pour chaque étape, combien de titres manquent et quelle commande relancer.

Usage :
    python scripts/check_data.py                 # comptages (quelques secondes)
    python scripts/check_data.py --files 200     # + ouvre toutes les pochettes et 200 audios au hasard
    python scripts/check_data.py --write         # + écrit les listes d'identifiants manquants
                                                 #   dans data/reports/missing_*.txt
"""
import argparse
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(os.environ.get("DATA_DIR", "./data"))
META = DATA / "metadata"

p = argparse.ArgumentParser()
p.add_argument("--files", type=int, default=0, metavar="N",
               help="ouvrir toutes les pochettes et N fichiers audio tirés au hasard (lent)")
p.add_argument("--write", action="store_true", help="écrire les listes de manquants dans data/reports/")
args = p.parse_args()

problems = []      # (message, commande à lancer)
missing_lists = {}


def section(title):
    print(f"\n== {title}")


def show(label, n, total=None):
    pct = f"  ({100 * n / total:5.1f} %)" if total else ""
    print(f"  {label:<44} {n:>7,}{pct}")


def sample(ids, k=5):
    return sorted(ids)[:k]


def ids_in(folder, ext):
    folder = DATA / folder
    if not folder.is_dir():
        return set(), [], []
    files = list(folder.glob(f"*{ext}"))
    empty = [f.name for f in files if f.stat().st_size == 0]
    partial = [f.name for f in folder.iterdir() if f.suffix in (".part", ".tmp")]
    return {f.stem for f in files if f.stat().st_size > 0}, empty, partial


# 1. Titres visés -----------------------------------------------------------------------------
section("Titres visés (singles.parquet)")
singles_path = META / "singles.parquet"
if singles_path.exists():
    target = set(pd.read_parquet(singles_path, columns=["album_id"]).album_id.astype(str))
    show("titres à télécharger", len(target))
else:
    target = None
    print("  absent : lancer d'abord 00 à 03 (src/dataset/)")

# 2. Téléchargement ---------------------------------------------------------------------------
section("Téléchargement (04_download.py)")
covers, covers_empty, covers_part = ids_in("covers", ".jpg")
audio, audio_empty, audio_part = ids_in("audio", ".mp3")
both = covers & audio
total = len(target) if target else None
show("pochettes présentes", len(covers), total)
show("audios présents", len(audio), total)
show("les deux (titre utilisable)", len(both), total)
if covers_empty or audio_empty:
    print(f"  ⚠️  fichiers vides : {len(covers_empty)} pochettes, {len(audio_empty)} audios "
          f"(ex. {(covers_empty + audio_empty)[:3]})")
    problems.append(("fichiers vides", "les supprimer puis relancer 04_download.py --all"))
if covers_part or audio_part:
    print(f"  ⚠️  {len(covers_part) + len(audio_part)} fichiers .part/.tmp : un téléchargement "
          "est en cours ou a été interrompu")
    problems.append(("téléchargements interrompus (.part)", "vérifier que 04_download.py est fini, puis le relancer"))
if covers ^ audio:
    print(f"  pochette sans audio : {len(covers - audio)}, audio sans pochette : {len(audio - covers)}")

log_path = META / "download_log.csv"
if log_path.exists():
    log = (pd.read_csv(log_path, dtype={"album_id": str})
             .drop_duplicates("album_id", keep="last"))
    failed = log[~(log.cover_ok & log.audio_ok)]
    show("échecs dans download_log.csv", len(failed), len(log))
    if len(failed):
        for err, n in failed.error.fillna("").str[:70].value_counts().head(5).items():
            print(f"      {n:>6}  {err or '(pas de message)'}")
    never_tried = (target - set(log.album_id)) if target else set()
else:
    print("  download_log.csv absent")
    never_tried = (target - both) if target else set()

if target:
    todo = target - both
    show("titres visés encore sans pochette+audio", len(todo), len(target))
    show("  dont jamais tentés", len(never_tried & todo), len(target))
    missing_lists["download"] = todo
    if never_tried & todo:
        problems.append((f"{len(never_tried & todo)} titres jamais tentés : téléchargement pas fini",
                         "python src/dataset/04_download.py --all"))

# 3. Nettoyage des pochettes ------------------------------------------------------------------
section("Nettoyage des pochettes (05_cover_duplicates.py, 06_clean_covers.py)")
clean_path = META / "covers_clean.parquet"
kept = both
if clean_path.exists():
    clean = pd.read_parquet(clean_path)
    clean["album_id"] = clean.album_id.astype(str)
    kept = set(clean.album_id[clean.garde]) & both
    show("titres examinés", len(clean))
    show("pochettes unies retirées", int(clean.unie.sum()), len(clean))
    show("doublons retirés", int(clean.doublon_retire.sum()), len(clean))
    show("titres gardés (et présents sur disque)", len(kept), len(clean))
    not_cleaned = both - set(clean.album_id)
    if not_cleaned:
        show("⚠️  téléchargés mais pas encore examinés", len(not_cleaned), len(both))
        problems.append((f"{len(not_cleaned)} titres pas passés par le nettoyage",
                         "python src/dataset/05_cover_duplicates.py && python src/dataset/06_clean_covers.py"))
        # Pas encore triés : on les compte quand même pour CLIP et MERT, qu'il faudra calculer.
        kept = kept | not_cleaned
        print(f"  (vecteurs ci-dessous comptés sur gardés + pas encore examinés = {len(kept):,})")
else:
    print("  covers_clean.parquet absent : on prend tous les titres téléchargés")
    problems.append(("nettoyage pas fait", "python src/dataset/05_cover_duplicates.py && python src/dataset/06_clean_covers.py"))

flags_path = META / "cover_flags.parquet"
if flags_path.exists():
    flags = pd.read_parquet(flags_path)
    flags["album_id"] = flags.album_id.astype(str)
    in_kept = flags[flags.album_id.isin(kept)]
    print(f"  signalés parmi les gardés : texte {int(in_kept.texte.sum())}, photo {int(in_kept.photo.sum())}, "
          f"nsfw {int(in_kept.nsfw.sum())}  (sur {len(kept):,})")
    if kept - set(flags.album_id):
        show("⚠️  gardés mais pas encore signalés (07)", len(kept - set(flags.album_id)), len(kept))
        problems.append(("signalements pas à jour", "python src/dataset/07_flag_covers.py  (après extract_clip)"))
else:
    print("  cover_flags.parquet absent (07_flag_covers.py pas lancé)")

# 4. Vecteurs ---------------------------------------------------------------------------------
section("Vecteurs (features)")
clip_path = DATA / "features" / "clip_covers.npz"
if clip_path.exists():
    with np.load(clip_path) as z:
        clip_ids = set(z["ids"].astype(str).tolist())
        shape = z["embeds"].shape
        bad = int((~np.isfinite(z["embeds"])).any(axis=1).sum())
    show(f"CLIP {shape}", len(clip_ids & kept), len(kept))
    if bad:
        print(f"  ⚠️  {bad} vecteurs CLIP contiennent NaN/inf")
    missing_lists["clip"] = kept - clip_ids
else:
    print("  clip_covers.npz absent")
    missing_lists["clip"] = kept
if missing_lists["clip"]:
    problems.append((f"{len(missing_lists['clip'])} pochettes gardées sans vecteur CLIP",
                     "python src/features/extract_clip.py --covers data/covers --out data/features/clip_covers.npz"))

for model in ("mert330", "mert95"):
    mert_ids, _, mert_tmp = ids_in(Path("features") / model, ".npz")
    if not mert_ids and model == "mert95":
        continue
    show(f"MERT {model}", len(mert_ids & kept), len(kept))
    if mert_tmp:
        print(f"  {len(mert_tmp)} fichiers .tmp : extraction en cours ou interrompue")
    missing_lists[model] = kept - mert_ids
    if missing_lists[model]:
        # Les morceaux < 30 s sont volontairement sautés : ils resteront « manquants ».
        problems.append((f"{len(missing_lists[model])} audios gardés sans vecteur {model} "
                         "(dont les morceaux < 30 s, sautés exprès)",
                         f"CUDA_VISIBLE_DEVICES=0 python src/features/extract_mert.py --audio data/audio --model {model}"))

# 5. Ouverture des fichiers (optionnel) -------------------------------------------------------
if args.files:
    section("Ouverture des fichiers")
    from PIL import Image
    broken_covers = []
    for aid in sorted(kept):
        try:
            with Image.open(DATA / "covers" / f"{aid}.jpg") as im:
                im.verify()
        except Exception as e:
            broken_covers.append((aid, type(e).__name__))
    show("pochettes illisibles", len(broken_covers), len(kept))

    import librosa
    rng = random.Random(0)
    picked = rng.sample(sorted(kept), min(args.files, len(kept)))
    broken_audio, durations = [], []
    for aid in picked:
        try:
            durations.append(librosa.get_duration(path=DATA / "audio" / f"{aid}.mp3"))
        except Exception as e:
            broken_audio.append((aid, type(e).__name__))
    show(f"audios illisibles (sur {len(picked)} tirés)", len(broken_audio), len(picked))
    if durations:
        d = np.array(durations)
        print(f"  durées : médiane {np.median(d):.0f} s, min {d.min():.0f} s, "
              f"< 30 s : {(d < 30).sum()}")
    for aid, err in (broken_covers + broken_audio)[:5]:
        print(f"      {aid}  {err}")
    if broken_covers or broken_audio:
        problems.append(("fichiers illisibles", "supprimer ces fichiers puis relancer 04_download.py --all"))

# Bilan ---------------------------------------------------------------------------------------
if args.write:
    out = DATA / "reports"
    out.mkdir(parents=True, exist_ok=True)
    for name, ids in missing_lists.items():
        (out / f"missing_{name}.txt").write_text("".join(f"{i}\n" for i in sorted(ids)))
    print(f"\nListes écrites dans {out}/missing_*.txt")

section("Bilan")
if not problems:
    print(f"  ✅ tout est à jour : {len(kept):,} titres prêts (pochette, audio, CLIP, MERT)")
else:
    for msg, cmd in problems:
        print(f"  ❌ {msg}\n       -> {cmd}")
