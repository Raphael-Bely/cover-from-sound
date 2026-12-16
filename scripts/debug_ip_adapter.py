#!/usr/bin/env python3
"""Diagnostic du test oracle : d'où vient l'écart entre la vraie pochette et l'image générée ?

Pour quelques albums, génère la même image de quatre façons et les met côte à côte :
  A. référence diffusers : on donne la vraie pochette, diffusers calcule lui-même le vecteur ;
  B. nos vecteurs (clip_covers.npz), une image à la fois ;
  C. nos vecteurs, toutes les images du lot ensemble (comme generate.py --batch_size 8) ;
  D. comme B, mais sans prompt texte (l'image seule guide la génération).
Affiche aussi le cosinus entre le vecteur de diffusers et le nôtre (doit être ≈ 1).

Lecture :
  - A ne ressemble pas à la pochette  -> limite d'IP-Adapter lui-même (régler ip_scale, prompt) ;
  - A ressemble mais pas B            -> nos vecteurs diffèrent de ceux de diffusers (voir cosinus) ;
  - B ressemble mais pas C            -> bug de mise en lot dans generate.py ;
  - D ressemble mieux que B           -> le prompt « album cover art » écrase l'image.

    python scripts/debug_ip_adapter.py --n 8
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "features"))
sys.path.insert(0, str(ROOT / "src" / "generation"))
from extract_clip import load  # noqa: E402
from generate import IP_ADAPTER_REPO, IP_ADAPTER_WEIGHTS, SD_MODEL, seed_for  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--covers", type=Path, default=ROOT / "data/covers")
p.add_argument("--clip_npz", type=Path, default=ROOT / "data/features/clip_covers.npz")
p.add_argument("--ids", nargs="*", default=None, help="albums à tester (défaut : les --n premiers du npz)")
p.add_argument("--n", type=int, default=8)
p.add_argument("--ip_scale", type=float, default=0.8)
p.add_argument("--prompt", default="album cover art")
p.add_argument("--negative_prompt", default="text, letters, watermark, logo, low quality, blurry")
p.add_argument("--steps", type=int, default=25)
p.add_argument("--out", type=Path, default=ROOT / "outputs/debug_ip_adapter.jpg")
args = p.parse_args()

table = load(args.clip_npz)
ids = args.ids or sorted(table)[: args.n]
covers = {i: Image.open(next(args.covers.glob(f"{i}.*"))).convert("RGB") for i in ids}
device = "cuda"

pipe = StableDiffusionPipeline.from_pretrained(SD_MODEL, torch_dtype=torch.float16,
                                               safety_checker=None, requires_safety_checker=False)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
# Cette fois avec l'encodeur image : diffusers sait calculer lui-même le vecteur (référence A).
pipe.load_ip_adapter(IP_ADAPTER_REPO, subfolder="models", weight_name=IP_ADAPTER_WEIGHTS)
pipe.set_ip_adapter_scale(args.ip_scale)
pipe.set_progress_bar_config(disable=True)
pipe = pipe.to(device)
print("diffusers", __import__("diffusers").__version__, "| torch", torch.__version__)


def common(batch_ids, prompt):
    return dict(prompt=[prompt] * len(batch_ids), negative_prompt=[args.negative_prompt] * len(batch_ids),
                guidance_scale=7.5, num_inference_steps=args.steps, height=512, width=512,
                generator=[torch.Generator(device).manual_seed(seed_for(i, 0)) for i in batch_ids])


def ours(batch_ids):
    emb = torch.from_numpy(np.stack([table[i] for i in batch_ids]))[:, None, :].to(device, pipe.unet.dtype)
    return [torch.cat([torch.zeros_like(emb), emb])]


rows = {i: [covers[i]] for i in ids}
with torch.no_grad():
    for i in ids:
        # Vecteur calculé par diffusers à partir de l'image, comparé au nôtre.
        ref = pipe.prepare_ip_adapter_image_embeds([covers[i]], None, device, 1, True)[0]  # (2, 1, 1024)
        neg, pos = ref[0, 0].float().cpu().numpy(), ref[1, 0].float().cpu().numpy()
        mine = table[i]
        cos = float(pos @ mine / (np.linalg.norm(pos) * np.linalg.norm(mine)))
        print(f"{i}: cos(diffusers, nous) = {cos:.4f} | normes {np.linalg.norm(pos):.1f} / {np.linalg.norm(mine):.1f}"
              f" | négatif diffusers nul : {not neg.any()}")
        rows[i].append(pipe(**common([i], args.prompt), ip_adapter_image=[covers[i]]).images[0])          # A
        rows[i].append(pipe(**common([i], args.prompt), ip_adapter_image_embeds=ours([i])).images[0])     # B
    batch_imgs = pipe(**common(ids, args.prompt), ip_adapter_image_embeds=ours(ids)).images               # C
    for i, img in zip(ids, batch_imgs):
        rows[i].append(img)
    for i in ids:
        rows[i].append(pipe(**common([i], ""), ip_adapter_image_embeds=ours([i])).images[0])              # D

labels = ["vraie pochette", "A diffusers (image)", "B nos vecteurs, 1 par 1", "C nos vecteurs, en lot", "D B sans prompt"]
t, head = 256, 30
sheet = Image.new("RGB", (len(labels) * t, head + len(ids) * t), "white")
draw = ImageDraw.Draw(sheet)
for c, label in enumerate(labels):
    draw.text((c * t + 8, 8), label, fill="black")
for r, i in enumerate(ids):
    for c, img in enumerate(rows[i]):
        sheet.paste(img.resize((t, t)), (c * t, head + r * t))
    draw.text((4, head + r * t + 4), i, fill="red")
args.out.parent.mkdir(parents=True, exist_ok=True)
sheet.save(args.out, quality=90)
print(f"-> {args.out}")
