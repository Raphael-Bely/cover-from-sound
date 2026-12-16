#!/usr/bin/env python3
"""Planche de comparaison : une ligne par album, la vraie pochette puis une colonne par expérience.

    python src/eval/contact_sheet.py                                   # oracle, mix, mean, shuffle
    python src/eval/contact_sheet.py --exps fake_oracle outputs_mert330 --n 12 --out outputs/sheet_mert.jpg

Les images viennent de {root}/{exp}/images/{album_id}_s{graine}.png (generate.py) et les vraies
pochettes de data/covers/{album_id}.jpg. Une image signalée NSFW par Stable Diffusion
(noire) est marquée comme telle. Seule Pillow est nécessaire : se lance sur DeepEIRB,
puis on rapatrie un seul fichier.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DEFAULT_EXPS = ["fake_oracle", "fake_mix_a0.8", "fake_mix_a0.5", "fake_mean", "fake_shuffle"]


def font(size: int):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def placeholder(thumb: int, text: str) -> Image.Image:
    img = Image.new("RGB", (thumb, thumb), (90, 90, 90))
    ImageDraw.Draw(img).text((thumb // 2, thumb // 2), text, fill="white", font=font(thumb // 10), anchor="mm")
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--exps", nargs="+", default=DEFAULT_EXPS, help="dossiers d'expériences dans --root")
    p.add_argument("--covers", type=Path, default=Path("data/covers"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=20, help="nombre d'albums (lignes)")
    p.add_argument("--thumb", type=int, default=192, help="taille d'une vignette en pixels")
    p.add_argument("--out", type=Path, default=Path("outputs/contact_sheet.jpg"))
    args = p.parse_args()

    # Albums présents dans la première expérience, dans l'ordre des noms de fichiers.
    first = args.root / args.exps[0] / "images"
    ids = sorted(f.name.rsplit("_s", 1)[0] for f in first.glob(f"*_s{args.seed}.png"))[: args.n]
    if not ids:
        raise SystemExit(f"Aucune image *_s{args.seed}.png dans {first}")

    nsfw = {}
    for exp in args.exps:
        meta = args.root / exp / "images" / "generation.json"
        nsfw[exp] = set(json.loads(meta.read_text()).get("nsfw", [])) if meta.exists() else set()
    cos = {}
    summary = args.root / "fake_summary.csv"
    if summary.exists():
        with open(summary) as f:
            cos = {row["experience"]: float(row["cos_mean"]) for row in csv.DictReader(f)}

    cols = ["vraie pochette"] + [
        e.removeprefix("fake_") + (f"\ncos {cos[e]:.2f}" if e in cos else "") for e in args.exps
    ]
    t, pad, head, side = args.thumb, 6, args.thumb // 4, args.thumb // 2 + 20
    sheet = Image.new("RGB", (side + len(cols) * (t + pad), head + len(ids) * (t + pad)), "white")
    draw = ImageDraw.Draw(sheet)
    for c, label in enumerate(cols):
        draw.multiline_text((side + c * (t + pad) + t // 2, head // 2), label, fill="black",
                            font=font(t // 11), anchor="mm", align="center")

    for r, album_id in enumerate(ids):
        y = head + r * (t + pad)
        draw.text((side - 8, y + t // 2), album_id, fill="black", font=font(t // 11), anchor="rm")
        cover = next(args.covers.glob(f"{album_id}.*"), None)
        tiles = [Image.open(cover).convert("RGB") if cover else placeholder(t, "absente")]
        for exp in args.exps:
            name = f"{album_id}_s{args.seed}"
            path = args.root / exp / "images" / f"{name}.png"
            if name in nsfw[exp]:
                tiles.append(placeholder(t, "NSFW (noire)"))
            elif path.exists():
                tiles.append(Image.open(path).convert("RGB"))
            else:
                tiles.append(placeholder(t, "absente"))
        for c, tile in enumerate(tiles):
            sheet.paste(tile.resize((t, t)), (side + c * (t + pad), y))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=90)
    print(f"{len(ids)} albums × {len(cols)} colonnes -> {args.out}")


if __name__ == "__main__":
    main()
