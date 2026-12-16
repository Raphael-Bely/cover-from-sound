#!/usr/bin/env python3
"""Passe chaque morceau dans MERT une seule fois et garde ce dont le traducteur a besoin.

Entrée : un dossier avec un fichier audio par album, nommé d'après l'album_id
(par exemple data/audio/123456.mp3, comme l'écrit src/dataset/04_download.py).

Pour chaque morceau :
  1. lecture en mono, rééchantillonnage en 24 kHz ;
  2. découpe du morceau ENTIER en fenêtres de 5 s (contexte prévu pour MERT) ;
  3. MERT sur chaque fenêtre, toutes les couches cachées, moyenne dans le temps
     -> une matrice (couches, dim) par fenêtre ;
  4. on garde :
     - `excerpts` (K, 6, couches, dim) : K extraits de 30 s = 6 fenêtres consécutives,
       pris entre 10 % et 90 % de la durée (on évite intro et fin, PLAN 3.6).
       L'extrait 0 est centré : c'est celui de la validation et du test.
       Les extraits 1.. servent d'augmentation en entraînement.
     - `track` (couches, dim) : moyenne sur toutes les fenêtres du morceau (sous-question 3).
     - `starts_s` (K,) : début de chaque extrait, en secondes.
     - `duration_s` : durée du morceau.

Sortie : un fichier par morceau, data/features/{encodeur}/{album_id}.npz (float16),
plus info.json (modèle, réglages). Un fichier par morceau permet de reprendre après
un arrêt et d'ajouter des morceaux sans tout recalculer. Le découpage train/val/test
se fait au chargement, avec `load()` et une liste d'identifiants (data/ids/*.txt).

    python src/features/extract_mert.py --audio data/audio --model mert330
    python src/features/extract_mert.py --audio data/audio --model mert95 --ids data/ids/pilot.txt

Côté traducteur :
    from extract_mert import load
    ids, X, missing = load("data/features/mert330", "data/ids/train.txt")   # X : (N, K, 6, 25, 1024)
    ids, X, missing = load("data/features/mert330", "data/ids/test.txt", excerpt=0)  # (N, 6, 25, 1024)
"""
from __future__ import annotations

import argparse
import json
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MODELS = {
    "mert330": "m-a-p/MERT-v1-330M",  # 25 états cachés × 1024
    "mert95": "m-a-p/MERT-v1-95M",    # 13 états cachés × 768
}
SR = 24_000
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus"}
# Position de chaque extrait dans la zone autorisée [10 %, 90 %] : le premier est centré.
EXCERPT_POSITIONS = [0.5, 0.15, 0.85, 0.33, 0.67]


# ---------------------------------------------------------------- lecture (sans torch)

def load(feature_dir: str | Path, ids: str | Path | list[str], what: str = "excerpts",
         excerpt: int | None = None) -> tuple[list[str], np.ndarray, list[str]]:
    """Empile les vecteurs MERT d'une liste d'albums.

    ids     : liste d'album_id, ou chemin d'un fichier texte (un id par ligne).
    what    : "excerpts" -> (N, K, 6, couches, dim) ; "track" -> (N, couches, dim).
    excerpt : avec what="excerpts", ne garder qu'un extrait -> (N, 6, couches, dim).
              0 = extrait centré (validation, test).
    Retourne (ids trouvés, tableau float16, ids sans fichier). L'ordre des ids est conservé.
    """
    feature_dir = Path(feature_dir)
    if not isinstance(ids, list):
        ids = [line.strip() for line in Path(ids).read_text().splitlines() if line.strip()]
    found, arrays, missing = [], [], []
    for album_id in ids:
        path = feature_dir / f"{album_id}.npz"
        if not path.exists():
            missing.append(album_id)
            continue
        with np.load(path) as data:
            arr = data[what]
        if what == "excerpts" and excerpt is not None:
            arr = arr[excerpt]
        found.append(album_id)
        arrays.append(arr)
    if not arrays:
        raise SystemExit(f"Aucun vecteur MERT trouvé dans {feature_dir} pour ces identifiants.")
    return found, np.stack(arrays), missing


def excerpt_starts(n_windows: int, n_excerpts: int, excerpt_windows: int) -> list[int]:
    """Indices de la première fenêtre de chaque extrait, entre 10 % et 90 % du morceau."""
    lo = math.ceil(0.1 * n_windows)
    hi = math.ceil(0.9 * n_windows) - excerpt_windows   # dernier début possible
    if hi < lo:                                         # morceau court : on oublie la marge
        lo, hi = 0, n_windows - excerpt_windows
    return [round(lo + f * (hi - lo)) for f in EXCERPT_POSITIONS[:n_excerpts]]


def list_audio(audio_dir: Path, ids_file: Path | None) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in sorted(audio_dir.iterdir()):
        if path.suffix.lower() in AUDIO_EXTENSIONS:
            if path.stem in files:
                raise SystemExit(f"Deux fichiers audio pour l'album {path.stem} : {files[path.stem].name} et {path.name}")
            files[path.stem] = path
    if ids_file is not None:
        wanted = [line.strip() for line in ids_file.read_text().splitlines() if line.strip()]
        absent = [i for i in wanted if i not in files]
        if absent:
            print(f"{len(absent)} identifiants de {ids_file} sans fichier audio (ignorés), ex. : {absent[:5]}")
        files = {i: files[i] for i in wanted if i in files}
    return files


def read_audio(path: Path) -> np.ndarray:
    import librosa
    wav, _ = librosa.load(path, sr=SR, mono=True)
    return wav.astype(np.float32)


# ---------------------------------------------------------------- calcul (torch)

def parse_args():
    p = argparse.ArgumentParser(description="Vecteurs MERT par fenêtre de 5 s, extraits de 30 s et morceau entier.")
    p.add_argument("--audio", type=Path, default=Path("data/audio"), help="dossier de fichiers {album_id}.mp3")
    p.add_argument("--model", choices=sorted(MODELS), default="mert330")
    p.add_argument("--out_dir", type=Path, default=None, help="Par défaut : data/features/{model}")
    p.add_argument("--ids", type=Path, default=None, help="Ne traiter que ces albums (un id par ligne).")
    p.add_argument("--limit", type=int, default=None, help="Ne traiter que les N premiers morceaux.")
    p.add_argument("--n_excerpts", type=int, default=3, help="Extraits de 30 s gardés par morceau (1 à 5).")
    p.add_argument("--window_s", type=float, default=5.0)
    p.add_argument("--excerpt_windows", type=int, default=6, help="Fenêtres par extrait (6 × 5 s = 30 s).")
    p.add_argument("--batch_size", type=int, default=16, help="Fenêtres de 5 s passées ensemble dans MERT.")
    p.add_argument("--workers", type=int, default=4, help="Lectures audio en parallèle.")
    p.add_argument("--fp16", action="store_true", help="MERT en float16 (plus rapide, moins précis).")
    p.add_argument("--device", default=None, help="cuda, mps ou cpu (par défaut : le meilleur disponible)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if not 1 <= args.n_excerpts <= len(EXCERPT_POSITIONS):
        p.error(f"--n_excerpts doit être entre 1 et {len(EXCERPT_POSITIONS)}")
    return args


def load_mert(name: str, device: str, fp16: bool):
    import torch
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    repo = MODELS[name]
    # MERT a son propre code sur le Hub (trust_remote_code). Le prétraitement diffère
    # selon la taille (normalisation ou non), d'où le processeur propre à chaque modèle.
    processor = Wav2Vec2FeatureExtractor.from_pretrained(repo, trust_remote_code=True)
    model = AutoModel.from_pretrained(repo, trust_remote_code=True)
    model = model.to(device, torch.float16 if fp16 else torch.float32).eval()
    assert processor.sampling_rate == SR, processor.sampling_rate
    return processor, model


def embed_windows(wav: np.ndarray, processor, model, args) -> np.ndarray:
    """Morceau -> (fenêtres, couches, dim) : moyenne temporelle de chaque état caché, par fenêtre de 5 s."""
    import torch

    win = int(args.window_s * SR)
    n = len(wav) // win                       # la fin incomplète (< 5 s) est ignorée
    windows = wav[: n * win].reshape(n, win)
    dtype = next(model.parameters()).dtype
    out = []
    with torch.no_grad():
        for k in range(0, n, args.batch_size):
            batch = list(windows[k : k + args.batch_size])
            inputs = processor(batch, sampling_rate=SR, return_tensors="pt")
            x = inputs["input_values"].to(args.device, dtype)
            hidden = hidden_states(model, x)                      # couches × (B, T, dim)
            h = torch.stack(hidden, dim=1).float().mean(dim=2)    # (B, couches, dim)
            out.append(h.cpu().numpy())
    return np.concatenate(out)


def hidden_states(model, x) -> tuple:
    """Les 1 + L états cachés de MERT, comme `output_hidden_states=True` en transformers 4.x.

    Le code de MERT sur le Hub demande ces états à l'encodeur HuBERT de transformers, qui les
    ignore dans les versions récentes (hidden_states = None). On les relève donc avec des hooks :
      état 0      = entrée de la 1re couche du Transformer ;
      états 1..L-1 = sorties des couches 1..L-1 ;
      état L      = sortie finale du modèle (après la normalisation finale pour MERT-330M).
    Même définition que transformers 4.x, quelle que soit la version installée.
    """
    layers = model.encoder.layers
    captured = {}

    def before_first(module, args, kwargs):
        captured["input"] = args[0] if args else kwargs["hidden_states"]

    def after(k):
        def hook(module, args, output):
            captured[k] = output[0] if isinstance(output, tuple) else output
        return hook

    handles = [layers[0].register_forward_pre_hook(before_first, with_kwargs=True)]
    handles += [layer.register_forward_hook(after(k)) for k, layer in enumerate(layers[:-1])]
    try:
        last = model(input_values=x).last_hidden_state
    finally:
        for h in handles:
            h.remove()
    return (captured["input"], *(captured[k] for k in range(len(layers) - 1)), last)


def main():
    args = parse_args()
    import torch

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out_dir = args.out_dir or Path("data/features") / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.audio.is_dir():
        raise SystemExit(f"{args.audio} introuvable. data/ n'est pas dans git : téléchargez d'abord l'audio "
                         f"(src/dataset/04_download.py) ou copiez-le sur cette machine.")
    files = list_audio(args.audio, args.ids)
    todo = [i for i in files if args.overwrite or not (out_dir / f"{i}.npz").exists()]
    n_done, n_missing = len(files) - len(todo), len(todo)
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(files)} fichiers audio, {n_done} déjà traités, {n_missing} restants, "
          f"{len(todo)} calculés maintenant -> {out_dir}")
    if not todo:
        return

    processor, model = load_mert(args.model, args.device, args.fp16)
    info = {
        "model": MODELS[args.model], "sampling_rate": SR, "window_s": args.window_s,
        "excerpt_windows": args.excerpt_windows, "n_excerpts": args.n_excerpts,
        "excerpt_positions": EXCERPT_POSITIONS[: args.n_excerpts], "fp16_model": args.fp16,
        "n_hidden_states": model.config.num_hidden_layers + 1, "dim": model.config.hidden_size,
        "content": "excerpts (K, fenêtres, couches, dim) et track (couches, dim) : moyennes temporelles, float16",
    }
    (out_dir / "info.json").write_text(json.dumps(info, indent=2))

    from tqdm import tqdm

    skipped = []
    min_windows = args.excerpt_windows
    with ThreadPoolExecutor(args.workers) as pool:
        # Lecture audio en avance (bornée) pendant que le GPU calcule.
        pending: deque = deque()
        queue = iter(todo)
        for album_id in queue:
            pending.append((album_id, pool.submit(read_audio, files[album_id])))
            if len(pending) >= 2 * args.workers:
                break
        bar = tqdm(total=len(todo), desc=f"MERT {args.model}")
        while pending:
            album_id, fut = pending.popleft()
            nxt = next(queue, None)
            if nxt is not None:
                pending.append((nxt, pool.submit(read_audio, files[nxt])))
            bar.update()
            try:
                wav = fut.result()
            except Exception as err:  # fichier corrompu ou format illisible
                skipped.append((album_id, f"lecture : {err}"))
                continue
            duration = len(wav) / SR
            if duration < min_windows * args.window_s:
                skipped.append((album_id, f"trop court ({duration:.1f} s)"))
                continue
            per_window = embed_windows(wav, processor, model, args)            # (n, couches, dim)
            starts = excerpt_starts(len(per_window), args.n_excerpts, args.excerpt_windows)
            excerpts = np.stack([per_window[s : s + args.excerpt_windows] for s in starts])
            tmp = out_dir / f"{album_id}.tmp.npz"
            np.savez(
                tmp,
                excerpts=excerpts.astype(np.float16),
                track=per_window.mean(axis=0).astype(np.float16),
                starts_s=np.array(starts, dtype=np.float32) * args.window_s,
                duration_s=np.float32(duration),
            )
            tmp.replace(out_dir / f"{album_id}.npz")  # un fichier présent est toujours complet
        bar.close()

    print(f"Terminé : {len(todo) - len(skipped)} morceaux écrits dans {out_dir}")
    if skipped:
        print(f"{len(skipped)} morceaux ignorés :")
        for album_id, why in skipped[:20]:
            print(f"  {album_id} : {why}")


if __name__ == "__main__":
    main()
