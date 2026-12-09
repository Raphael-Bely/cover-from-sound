"""Étape 1 : explorer UN fichier de métadonnées JamendoMaxCaps.

But : voir à quoi ressemblent les données AVANT d'écrire les filtres.
Ne télécharge que la liste des fichiers + un seul .jsonl (quelques Mo).

Usage :  python src/dataset/00_explore.py              (prend un fichier de 2020)
         python src/dataset/00_explore.py 2022-03-15.jsonl
"""
import json
import os
import sys
from collections import Counter

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

load_dotenv()
REPO = "amaai-lab/JamendoMaxCaps"
RAW_DIR = os.path.join(os.environ.get("DATA_DIR", "./data"), "raw_metadata")

# 1. Quels fichiers de métadonnées existent ?
#    On ne liste que les .jsonl de la racine : le dossier data/ contient l'audio (1 To).
files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
               if f.endswith(".jsonl") and "/" not in f)
print(f"{len(files)} fichiers .jsonl, du {files[0]} au {files[-1]}")
print("Nombre de fichiers par année :",
      dict(sorted(Counter(f[:4] for f in files).items())))

# 2. On en télécharge un seul
name = sys.argv[1] if len(sys.argv) > 1 else next(f for f in files if f.startswith("2020"))
path = hf_hub_download(REPO, name, repo_type="dataset", local_dir=RAW_DIR)
with open(path, encoding="utf-8") as fh:
    records = [json.loads(line) for line in fh if line.strip()]
print(f"\nFichier {name} : {len(records)} lignes")


# 3. Quels champs, et à quel point sont-ils remplis ?
def flatten(d, prefix=""):
    """Transforme {'a': {'b': 1}} en {'a.b': 1} pour voir aussi les champs imbriqués."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


flat = [flatten(r) for r in records]
keys = sorted({k for r in flat for k in r})
print(f"\n{len(keys)} champs (% de lignes où le champ est rempli) :")
for k in keys:
    filled = sum(1 for r in flat if r.get(k) not in (None, "", [], {}))
    example = next((r[k] for r in flat if r.get(k) not in (None, "", [], {})), None)
    print(f"  {k:<40} {100 * filled / len(flat):5.1f} %   ex : {str(example)[:60]}")

# 4. Un exemple complet, pour voir la structure réelle
print("\nExemple de ligne complète :")
print(json.dumps(records[0], indent=2, ensure_ascii=False)[:3000])

# 5. Doublons à l'intérieur du fichier, et nombre de titres par album
ids = [r.get("id") for r in records]
print(f"\nIdentifiants uniques : {len(set(ids))} / {len(ids)}")
album_key = next((k for k in ("album_id", "albumid") if k in keys), None)
if album_key:
    per_album = Counter(r.get(album_key) for r in flat)
    print("Titres par album dans ce fichier (nb de titres : nb d'albums) :",
          dict(sorted(Counter(per_album.values()).items())[:10]))