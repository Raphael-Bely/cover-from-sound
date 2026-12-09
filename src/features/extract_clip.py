#!/usr/bin/env python3
"""Compute the CLIP vector of every cover once, to use as training targets.

Input: a folder with one image per album, named after the album id
(for example data/covers/123456.jpg).

Output: a single .npz file holding a table of vectors:
    ids     (N,)       album ids, as strings
    embeds  (N, 1024)  CLIP image vectors, float32, not normalized
    sha1    (N,)       hash of each image file, to notice a changed cover
Row i of `embeds` is the vector of album `ids[i]`. Use `load()` to get a
{album_id: vector} dict.

The encoder is the one bundled with IP-Adapter SD1.5, so these vectors are in
the space IP-Adapter expects at generation time. They are stored raw (not
normalized) because IP-Adapter needs their original scale: normalize inside
the loss instead.

Re-running only computes covers that are new or whose file changed, and the
file is saved regularly, so an interrupted run picks up where it stopped.
Vectors whose image has since been deleted are kept.

    python src/features/extract_clip.py --covers data/covers \
        --out data/features/clip_covers.npz
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

ENCODER_REPO = "h94/IP-Adapter"
ENCODER_SUBFOLDER = "models/image_encoder"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}

# album_id -> (vector, sha1 of the image file)
Vectors = dict[str, tuple[np.ndarray, str]]


def load(path: str | Path) -> dict[str, np.ndarray]:
    """Return {album_id: CLIP vector of shape (1024,)} from a file written by this script."""
    with np.load(path) as data:
        return dict(zip(data["ids"].tolist(), data["embeds"]))


def list_covers(covers_dir: Path) -> dict[str, Path]:
    covers: dict[str, Path] = {}
    for path in sorted(covers_dir.iterdir()):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.stem in covers:
            raise SystemExit(f"Two covers for album {path.stem}: {covers[path.stem].name} and {path.name}")
        covers[path.stem] = path
    return covers


def sha1_of(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_existing(out: Path) -> Vectors:
    if not out.exists():
        return {}
    with np.load(out) as data:
        return {
            album_id: (vec, sha1)
            for album_id, vec, sha1 in zip(data["ids"].tolist(), data["embeds"], data["sha1"].tolist())
        }


def save(out: Path, vectors: Vectors) -> None:
    """Write all vectors to `out`, replacing the old file in one step so a crash never leaves it half-written."""
    if not vectors:
        return
    ids = sorted(vectors)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(
        tmp,
        ids=np.array(ids, dtype=str),
        embeds=np.stack([vectors[i][0] for i in ids]).astype(np.float32),
        sha1=np.array([vectors[i][1] for i in ids], dtype=str),
    )
    os.replace(tmp, out)


@torch.no_grad()
def embed(model, processor, images: list[Image.Image], device: str) -> np.ndarray:
    pixels = processor(images=images, return_tensors="pt").pixel_values.to(device)
    return model(pixel_values=pixels).image_embeds.float().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute the CLIP vector of every cover.")
    parser.add_argument("--covers", type=Path, default=Path("data/covers"), help="folder of {album_id}.jpg files")
    parser.add_argument("--out", type=Path, default=Path("data/features/clip_covers.npz"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=20, help="save the file every N batches")
    parser.add_argument("--device", default=pick_device())
    args = parser.parse_args()

    covers = list_covers(args.covers)
    hashes = {album_id: sha1_of(path) for album_id, path in tqdm(covers.items(), desc="hashing")}
    vectors = load_existing(args.out)
    todo = [album_id for album_id in covers if album_id not in vectors or vectors[album_id][1] != hashes[album_id]]
    print(f"{len(covers)} covers found, {len(vectors)} vectors already in {args.out}, {len(todo)} to compute")
    if not todo:
        return

    model = CLIPVisionModelWithProjection.from_pretrained(ENCODER_REPO, subfolder=ENCODER_SUBFOLDER)
    model = model.to(args.device, torch.float32).eval()
    size = model.config.image_size
    processor = CLIPImageProcessor(size=size, crop_size=size)  # same preprocessing as diffusers' IP-Adapter
    args.out.parent.mkdir(parents=True, exist_ok=True)

    failed = []
    batches = [todo[k : k + args.batch_size] for k in range(0, len(todo), args.batch_size)]
    for n, batch in enumerate(tqdm(batches, desc="CLIP"), start=1):
        ids, images = [], []
        for album_id in batch:
            try:
                images.append(Image.open(covers[album_id]).convert("RGB"))
                ids.append(album_id)
            except OSError as err:  # corrupted or truncated download
                failed.append(album_id)
                tqdm.write(f"skipping {covers[album_id].name}: {err}")
        if images:
            for album_id, vec in zip(ids, embed(model, processor, images, args.device)):
                vectors[album_id] = (vec, hashes[album_id])
        if n % args.save_every == 0:
            save(args.out, vectors)
    save(args.out, vectors)

    print(f"{len(vectors)} vectors saved to {args.out}")
    if failed:
        print(f"{len(failed)} covers could not be read: {', '.join(failed)}")


if __name__ == "__main__":
    main()
