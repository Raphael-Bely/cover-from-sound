"""Fabrique de fausses prédictions du traducteur, à partir des vrais vecteurs CLIP.

Sert à tester generate.py et evaluate.py avant que le traducteur existe, et à mesurer
quelle précision il doit atteindre pour que l'image ressemble encore à la vraie pochette.

Expériences produites (une par dossier, au format du dépôt) :
    oracle          le vrai vecteur : borne haute
    mix_a{a}        a·vrai + (1-a)·moyenne  → traducteur qui « hésite » vers la pochette moyenne
    noise_s{s}      vrai + bruit gaussien    → traducteur imprécis
    mean            la pochette moyenne pour tous : ce qu'un traducteur paresseux prédirait
    shuffle         le vecteur d'une AUTRE pochette : traducteur qui se trompe complètement

Par défaut, chaque vecteur dégradé est remis à la norme du vrai vecteur, pour ne tester que la
direction (ce qui compte pour CLIP) sans changer l'échelle attendue par IP-Adapter.

Entrée : data/features/clip_covers.npz, écrit par src/features/extract_clip.py
         (ids, embeds (N, 1024) bruts, sha1). Lu directement avec numpy, sans charger torch.
         --ids     : les identifiants à dégrader (le « test ») ; défaut : tout le fichier
         --mean_ids: ceux qui servent à calculer la pochette moyenne (le « train ») ; défaut : --ids
Sortie : {out_root}/fake_{nom}/{split}.npy, {split}_ids.txt, info.json (cosinus moyen avec le vrai)
         {out_root}/fake_summary.csv
         Même format que les prédictions du traducteur : generate.py les lit avec --exp_dir.

Exemple :
    python src/generation/fake_preds.py --ids data/ids/test.txt --mean_ids data/ids/train.txt --split test
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip_npz", type=Path, default=Path("data/features/clip_covers.npz"))
    p.add_argument("--ids", type=Path, default=None, help="Identifiants à dégrader, un par ligne.")
    p.add_argument("--mean_ids", type=Path, default=None,
                   help="Identifiants pour la pochette moyenne (normalement le train). Défaut : --ids.")
    p.add_argument("--split", default="all", help="Nom donné aux fichiers de sortie : {split}.npy.")
    p.add_argument("--out_root", type=Path, default=Path("outputs"))
    p.add_argument("--alphas", type=float, nargs="*", default=[0.9, 0.8, 0.7, 0.6, 0.5, 0.3])
    p.add_argument("--noise", type=float, nargs="*", default=[0.25, 0.5, 1.0, 2.0],
                   help="Écart-type du bruit, relatif à l'écart-type de chaque vecteur.")
    p.add_argument("--no_renorm", action="store_true", help="Ne remet pas les vecteurs à la norme du vrai.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_table(path: Path) -> dict[str, np.ndarray]:
    """Même résultat que load() de src/features/extract_clip.py : {album_id: vecteur (1024,)}."""
    if not path.exists():
        raise SystemExit(f"{path} introuvable : lancez d'abord src/features/extract_clip.py (data/ n'est pas dans git)")
    with np.load(path) as data:
        return dict(zip(data["ids"].tolist(), data["embeds"].astype(np.float32)))


def select(table: dict[str, np.ndarray], ids_file: Path | None, what: str) -> tuple[list[str], np.ndarray]:
    ids = sorted(table) if ids_file is None else [l.strip() for l in ids_file.read_text().splitlines() if l.strip()]
    missing = [i for i in ids if i not in table]
    if missing:
        print(f"[attention] {what} : {len(missing)} identifiants sans vecteur CLIP, ignorés. Ex. : {missing[:5]}")
        ids = [i for i in ids if i in table]
    if not ids:
        raise SystemExit(f"{what} : aucun vecteur")
    return ids, np.stack([table[i] for i in ids])


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Permutation sans point fixe : aucun morceau ne garde sa propre pochette."""
    if n < 2:
        raise SystemExit("Il faut au moins 2 vecteurs pour l'expérience shuffle")
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    table = load_table(args.clip_npz)
    ids, true = select(table, args.ids, "vecteurs à dégrader")
    mean_ids, mean_vecs = select(table, args.mean_ids or args.ids, "pochette moyenne")
    mean = mean_vecs.mean(0)
    norms = np.linalg.norm(true, axis=1, keepdims=True)
    print(f"{len(ids)} vecteurs, norme moyenne {norms.mean():.2f}, pochette moyenne sur {len(mean_ids)} vecteurs")
    if set(mean_ids) & set(ids):
        print("[remarque] la pochette moyenne inclut des vecteurs dégradés : acceptable pour une simulation, pas pour l'évaluation")

    exps = {"oracle": ("oracle", None, true.copy())}
    for a in args.alphas:
        exps[f"mix_a{a:g}"] = ("mix", a, a * true + (1 - a) * mean)
    for s in args.noise:
        std = true.std(axis=1, keepdims=True)
        exps[f"noise_s{s:g}"] = ("noise", s, true + s * std * rng.standard_normal(true.shape).astype(np.float32))
    exps["mean"] = ("mean", None, np.repeat(mean[None], len(ids), axis=0))
    exps["shuffle"] = ("shuffle", None, true[derangement(len(ids), rng)])

    rows = []
    for name, (kind, param, pred) in exps.items():
        if not args.no_renorm and kind != "oracle":
            pred = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-8) * norms
        cos = cosine(pred, true)
        out = args.out_root / f"fake_{name}"
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / f"{args.split}.npy", pred.astype(np.float32))
        (out / f"{args.split}_ids.txt").write_text("\n".join(ids) + "\n")
        info = {"kind": kind, "param": param, "n": len(ids), "renorm": not args.no_renorm,
                "cos_mean": float(cos.mean()), "cos_std": float(cos.std())}
        (out / "info.json").write_text(json.dumps(info, indent=2))
        rows.append({"experience": f"fake_{name}", **info})
        print(f"fake_{name:<14} cosinus avec le vrai : {cos.mean():.3f} ± {cos.std():.3f}")

    with open(args.out_root / "fake_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
