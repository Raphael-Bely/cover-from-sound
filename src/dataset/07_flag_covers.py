"""Étape 7c : SIGNALER (sans retirer) les pochettes texte seul, les photos de personnes et les images NSFW.

Deux méthodes :
  - Texte / photo : CLIP « zéro-shot ». On compare le vecteur CLIP de chaque pochette (déjà calculé
    par src/features/extract_clip.py) à des phrases décrivant chaque catégorie, encodées par
    l'encodeur TEXTE du même modèle (OpenCLIP ViT-H/14, celui d'IP-Adapter). Aucun entraînement.
  - NSFW : le filtre officiel de Stable Diffusion (CompVis/stable-diffusion-safety-checker),
    le même que celui qu'utilise generate.py sur les images générées.

À lancer après :  python src/features/extract_clip.py --covers data/covers --out data/features/clip_covers.npz
Sorties : data/metadata/cover_flags.parquet  (album_id, p_texte, p_photo, texte, photo, nsfw)
          data/reports/flag_texte.png, flag_photo.png, flag_nsfw.png   (pour vérifier à l'œil)
Usage :   python src/dataset/07_flag_covers.py [--seuil 0.5]
Relancer ne repasse le filtre NSFW que sur les nouvelles pochettes.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPTextModelWithProjection

load_dotenv()
DATA_DIR = os.environ.get("DATA_DIR", "./data")
META = os.path.join(DATA_DIR, "metadata")
COVERS = os.path.join(DATA_DIR, "covers")
REPORTS = os.path.join(DATA_DIR, "reports")
CLIP_NPZ = os.path.join(DATA_DIR, "features", "clip_covers.npz")
OUT = os.path.join(META, "cover_flags.parquet")

# Modèle complet (image + texte) dont IP-Adapter a repris l'encodeur d'images
CLIP_FULL = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
# Plusieurs phrases par catégorie : la catégorie « autre » sert de point de comparaison.
PROMPTS = {
    "texte": ["an album cover with only text on a plain background",
              "typography, words written on a plain background",
              "a logo with the name of a band on a plain background"],
    "photo": ["a photo of a person", "a portrait photograph of a musician",
              "a selfie of a man", "a photo of a woman"],
    "autre": ["an album cover artwork", "an abstract digital illustration",
              "a landscape photograph", "a painting", "a photo of an object",
              "a colorful abstract pattern", "a drawing", "a photo of a city at night"],
}

p = argparse.ArgumentParser()
p.add_argument("--seuil", type=float, default=0.5, help="probabilité au-dessus de laquelle on signale")
p.add_argument("--batch", type=int, default=64)
args = p.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Vecteurs CLIP des pochettes (calculés par extract_clip.py)
with np.load(CLIP_NPZ) as d:
    ids, img = d["ids"].tolist(), d["embeds"].astype(np.float32)
img /= np.linalg.norm(img, axis=1, keepdims=True)
print(f"{len(ids):,} pochettes avec un vecteur CLIP")

# 2. Zéro-shot : similarité avec chaque phrase -> softmax -> probabilité par catégorie
tok = AutoTokenizer.from_pretrained(CLIP_FULL)
txt_model = CLIPTextModelWithProjection.from_pretrained(CLIP_FULL).to(device).eval()
labels = [c for c, ps in PROMPTS.items() for _ in ps]
with torch.no_grad():
    t = txt_model(**tok(sum(PROMPTS.values(), []), padding=True, return_tensors="pt").to(device)).text_embeds
t = torch.nn.functional.normalize(t, dim=-1).cpu().numpy()
logits = 100.0 * img @ t.T                        # 100 = échelle de température de CLIP
probs = np.exp(logits - logits.max(1, keepdims=True))
probs /= probs.sum(1, keepdims=True)
cat = {c: probs[:, [i for i, l in enumerate(labels) if l == c]].sum(1) for c in PROMPTS}
df = pd.DataFrame({"album_id": ids, "p_texte": cat["texte"], "p_photo": cat["photo"]})
df["texte"] = df.p_texte > args.seuil
df["photo"] = df.p_photo > args.seuil
del txt_model
torch.cuda.empty_cache()

# 3. NSFW : filtre de Stable Diffusion, seulement sur les pochettes pas encore vérifiées
old = pd.read_parquet(OUT)[["album_id", "nsfw"]] if os.path.exists(OUT) else pd.DataFrame(columns=["album_id", "nsfw"])
todo = sorted(set(ids) - set(old.album_id))
new = []
if todo:
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
    checker = StableDiffusionSafetyChecker.from_pretrained("CompVis/stable-diffusion-safety-checker").to(device).eval()
    proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")
    for k in tqdm(range(0, len(todo), args.batch), desc="NSFW"):
        batch = todo[k:k + args.batch]
        ims = [Image.open(os.path.join(COVERS, f"{a}.jpg")).convert("RGB") for a in batch]
        with torch.no_grad():
            pix = proc(images=ims, return_tensors="pt").pixel_values.to(device)
            # le filtre noircit les images signalées : on lui donne des images factices, seul le verdict compte
            _, flags = checker(images=np.zeros((len(ims), 1, 1, 3)), clip_input=pix)
        new += list(zip(batch, map(bool, flags)))
nsfw = pd.concat([old, pd.DataFrame(new, columns=["album_id", "nsfw"])], ignore_index=True)
df = df.merge(nsfw, on="album_id", how="left")
df.to_parquet(OUT, index=False)

# 4. Bilan
genres = pd.read_parquet(os.path.join(META, "singles.parquet"))[["album_id", "genre_main"]]
df = df.merge(genres, on="album_id", how="left")
n = len(df)
print(f"\nSignalées (seuil {args.seuil}) : texte {df.texte.sum():,} ({100 * df.texte.mean():.1f} %), "
      f"photo {df.photo.sum():,} ({100 * df.photo.mean():.1f} %), NSFW {int(df.nsfw.sum()):,}")
print("Part de pochettes texte / photo par genre (%) :")
print((100 * df.groupby("genre_main")[["texte", "photo"]].mean()).round(1).to_string())
print(f"\nSauvegardé : {OUT}")


# 5. Planches : les plus probables, et celles autour du seuil (les cas limites)
def sheet(rows, path, size=130):
    ncol = max(len(r[1]) for r in rows)
    im = Image.new("RGB", (190 + ncol * (size + 4), len(rows) * (size + 18)), "white")
    dr = ImageDraw.Draw(im)
    for r, (label, items) in enumerate(rows):
        y = r * (size + 18)
        dr.text((4, y + size // 2), label, fill="black")
        for c, (aid, val) in enumerate(items):
            with Image.open(os.path.join(COVERS, f"{aid}.jpg")) as cov:
                im.paste(cov.convert("RGB").resize((size, size)), (190 + c * (size + 4), y))
            dr.text((190 + c * (size + 4), y + size + 2), f"{val:.2f}", fill="black")
    im.save(path)
    print("Planche :", path)


os.makedirs(REPORTS, exist_ok=True)
for col, name in (("p_texte", "texte"), ("p_photo", "photo")):
    s = df.sort_values(col, ascending=False)
    border = df.iloc[(df[col] - args.seuil).abs().argsort()[:8]].sort_values(col, ascending=False)
    rows = [("plus probables", list(zip(s.album_id[:8], s[col][:8]))),
            ("plus probables (suite)", list(zip(s.album_id[8:16], s[col][8:16]))),
            (f"autour du seuil {args.seuil}", list(zip(border.album_id, border[col]))),
            ("au hasard", [(a, v) for a, v in df.sample(8, random_state=0)[["album_id", col]].itertuples(index=False)])]
    sheet(rows, os.path.join(REPORTS, f"flag_{name}.png"))
flagged = df[df.nsfw == True]  # noqa: E712
if len(flagged):
    # Les images NSFW ne sont pas affichées : seulement leurs identifiants, à vérifier à la main si besoin
    print("Pochettes signalées NSFW :", flagged.album_id.tolist()[:50])