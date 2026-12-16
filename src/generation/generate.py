"""Génère une pochette par vecteur CLIP (1024) avec IP-Adapter + Stable Diffusion 1.5 (gelés).

Deux façons de donner les vecteurs :
  1. Prédictions du traducteur (ou de fake_preds.py), dans un dossier d'expérience :
        {exp_dir}/{split}.npy        tableau (N, 1024), vecteurs CLIP prédits, NON normalisés
        {exp_dir}/{split}_ids.txt    N identifiants, dans le même ordre
  2. Test oracle : les vrais vecteurs, lus dans le fichier de src/features/extract_clip.py
        --clip_npz data/features/clip_covers.npz [--ids data/ids/test.txt]
     Les images vont alors dans {exp_dir}/images.

Sortie :
    {exp_dir}/images/{id}_s{seed}.png
    {exp_dir}/images/generation.json   réglages utilisés + images signalées NSFW

Reproductibilité : la graine de chaque image dépend de (identifiant, --seeds). Deux expériences
qui partagent les mêmes réglages partent donc du MÊME bruit pour un morceau donné : seule la
différence de vecteur explique la différence d'image. Sur une autre carte graphique ou une autre
version des bibliothèques, les images peuvent varier légèrement.

Exemples :
    # test oracle : les vrais vecteurs CLIP des pochettes
    python src/generation/generate.py --exp_dir outputs/oracle --clip_npz data/features/clip_covers.npz

    # prédictions du traducteur
    python src/generation/generate.py --exp_dir outputs/mert330 --split test

    # baseline « genre seul » : pas d'IP-Adapter, prompt construit depuis les métadonnées
    python src/generation/generate.py --exp_dir outputs/genre_only --no_ip \
        --metadata data/metadata.csv --prompt "album cover art, {genre}"
"""

import argparse
import csv
import json
import sys
import zlib
from pathlib import Path

SD_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
IP_ADAPTER_REPO = "h94/IP-Adapter"
IP_ADAPTER_WEIGHTS = "ip-adapter_sd15.bin"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp_dir", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--clip_npz", type=Path, default=None,
                   help="Test oracle : fichier .npz de extract_clip.py, utilisé à la place de {exp_dir}/{split}.npy.")
    p.add_argument("--ids", type=Path, default=None,
                   help="Avec --clip_npz : identifiants à générer, un par ligne. Défaut : tous ceux du fichier.")
    p.add_argument("--out_dir", type=Path, default=None, help="Par défaut : {exp_dir}/images")
    p.add_argument("--limit", type=int, default=None, help="Ne génère que les N premiers identifiants.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="Plusieurs graines = plusieurs variantes.")
    p.add_argument("--batch_size", type=int, default=1,
                   help="Images générées ensemble. Garder 1 avec IP-Adapter : sur DeepEIRB (diffusers 0.43, "
                        "torch 2.15) un lot > 1 mélange les vecteurs entre images (voir scripts/debug_ip_adapter.py).")
    # Réglages de génération, à fixer grâce au test oracle puis à garder identiques partout.
    p.add_argument("--ip_scale", type=float, default=0.8, help="Poids de l'image (IP-Adapter) face au texte.")
    p.add_argument("--prompt", default="album cover art",
                   help="Prompt commun. Peut contenir {genre} si --metadata est donné.")
    p.add_argument("--negative_prompt", default="text, letters, watermark, logo, low quality, blurry")
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--size", type=int, default=512)
    # Baselines
    p.add_argument("--no_ip", action="store_true", help="Sans IP-Adapter (baseline « genre seul »).")
    p.add_argument("--metadata", type=Path, default=None, help="CSV avec colonnes id et genre.")
    p.add_argument("--no_safety_checker", action="store_true",
                   help="Désactive le filtre NSFW de Stable Diffusion (déconseillé pour les démos).")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def seed_for(id_: str, seed: int) -> int:
    """Graine stable pour un couple (identifiant, graine), indépendante du batch et de l'ordre."""
    return (zlib.crc32(id_.encode()) + 1_000_003 * seed) % (2**32)


def read_ids(path: Path) -> list[str]:
    return [l.strip() for l in path.read_text().splitlines() if l.strip()]


def load_oracle(args):
    """Vrais vecteurs CLIP, lus avec la fonction load() de src/features/extract_clip.py."""
    import numpy as np
    if not args.clip_npz.exists():
        sys.exit(f"{args.clip_npz} introuvable. data/ n'est pas dans git : lancez d'abord\n"
                 f"  python src/features/extract_clip.py --covers data/covers --out {args.clip_npz}\n"
                 f"ou copiez ce fichier depuis la machine où il a été calculé.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "features"))
    from extract_clip import load  # {album_id: vecteur (1024,)}

    table = load(args.clip_npz)
    ids = read_ids(args.ids) if args.ids else sorted(table)
    missing = [i for i in ids if i not in table]
    if missing:
        print(f"[attention] {len(missing)} identifiants absents de {args.clip_npz}, ignorés. Ex. : {missing[:5]}",
              file=sys.stderr)
        ids = [i for i in ids if i in table]
    preds = np.stack([table[i] for i in ids]).astype("float32") if ids else np.zeros((0, 1024), "float32")
    return ids, preds


def load_inputs(args):
    if args.clip_npz is not None:
        ids, preds = load_oracle(args)
        if args.limit:
            ids, preds = ids[:args.limit], preds[:args.limit]
        return ids, preds

    ids = read_ids(args.exp_dir / f"{args.split}_ids.txt")
    preds = None
    if not args.no_ip:
        import numpy as np
        preds = np.load(args.exp_dir / f"{args.split}.npy").astype("float32")
        if preds.ndim != 2 or preds.shape[1] != 1024:
            sys.exit(f"{args.split}.npy doit être de forme (N, 1024), reçu {preds.shape}")
        if len(preds) != len(ids):
            sys.exit(f"{len(preds)} vecteurs pour {len(ids)} identifiants : les deux fichiers doivent correspondre")
    if args.limit:
        ids = ids[:args.limit]
        preds = None if preds is None else preds[:args.limit]
    return ids, preds


def build_prompts(args, ids):
    if "{genre}" not in args.prompt:
        return {i: args.prompt for i in ids}
    if args.metadata is None:
        sys.exit("Le prompt contient {genre} : il faut --metadata")
    with open(args.metadata, newline="") as f:
        genre = {row["id"]: (row.get("genre") or "").strip() for row in csv.DictReader(f)}
    return {i: args.prompt.format(genre=genre.get(i) or "music").strip(", ") for i in ids}


def build_pipeline(args):
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    kwargs = {"safety_checker": None, "requires_safety_checker": False} if args.no_safety_checker else {}
    pipe = StableDiffusionPipeline.from_pretrained(SD_MODEL, torch_dtype=dtype, **kwargs)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    if not args.no_ip:
        # image_encoder_folder=None : on fournit directement les vecteurs, l'encodeur image est inutile.
        pipe.load_ip_adapter(IP_ADAPTER_REPO, subfolder="models", weight_name=IP_ADAPTER_WEIGHTS,
                             image_encoder_folder=None)
        pipe.set_ip_adapter_scale(args.ip_scale)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(args.device)


def main():
    args = parse_args()
    import torch
    from tqdm import tqdm

    ids, preds = load_inputs(args)
    prompts = build_prompts(args, ids)
    out_dir = args.out_dir or args.exp_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Liste des images à produire : (position dans le fichier, identifiant, graine)
    jobs = [(k, i, s) for s in args.seeds for k, i in enumerate(ids)
            if args.overwrite or not (out_dir / f"{i}_s{s}.png").exists()]
    print(f"{len(jobs)} images à générer dans {out_dir}")
    if not jobs:
        return

    if args.batch_size > 1 and not args.no_ip:
        print(f"ATTENTION : --batch_size {args.batch_size} avec IP-Adapter. Vérifiez avec scripts/debug_ip_adapter.py "
              "que les images d'un lot ne se mélangent pas (colonne C).")
    pipe = build_pipeline(args)
    nsfw = []
    for start in tqdm(range(0, len(jobs), args.batch_size), desc="génération"):
        batch = jobs[start:start + args.batch_size]
        call = dict(
            prompt=[prompts[i] for _, i, _ in batch],
            negative_prompt=[args.negative_prompt] * len(batch),
            guidance_scale=args.guidance,
            num_inference_steps=args.steps,
            height=args.size, width=args.size,
            generator=[torch.Generator(args.device).manual_seed(seed_for(i, s)) for _, i, s in batch],
        )
        if not args.no_ip:
            emb = torch.from_numpy(preds[[k for k, _, _ in batch]])[:, None, :]  # (B, 1, 1024)
            emb = emb.to(args.device, pipe.unet.dtype)
            # Format attendu par diffusers avec guidance : [négatifs ; positifs] concaténés.
            # Le négatif est un vecteur nul, comme lorsque diffusers encode lui-même une image.
            call["ip_adapter_image_embeds"] = [torch.cat([torch.zeros_like(emb), emb])]
        with torch.no_grad():
            out = pipe(**call)
        flags = out.nsfw_content_detected or [False] * len(batch)
        for (_, i, s), img, flagged in zip(batch, out.images, flags):
            img.save(out_dir / f"{i}_s{s}.png")
            if flagged:
                nsfw.append(f"{i}_s{s}")

    info_path = out_dir / "generation.json"
    previous = json.loads(info_path.read_text()).get("nsfw", []) if info_path.exists() else []
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    info_path.write_text(json.dumps({"settings": settings, "sd_model": SD_MODEL,
                                     "ip_adapter": None if args.no_ip else f"{IP_ADAPTER_REPO}/{IP_ADAPTER_WEIGHTS}",
                                     "nsfw": sorted(set(previous) | set(nsfw))}, indent=2, ensure_ascii=False))
    print(f"Terminé. {len(nsfw)} image(s) signalée(s) NSFW (remplacées par du noir par Stable Diffusion).")


if __name__ == "__main__":
    main()
