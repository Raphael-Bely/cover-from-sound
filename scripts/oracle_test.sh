#!/bin/bash
# Test oracle complet : vecteurs CLIP des vraies pochettes → fausses prédictions → génération.
#
# À lancer depuis la racine du dépôt, sur une machine avec GPU et l'environnement Python activé :
#     bash scripts/oracle_test.sh [dossier_des_pochettes] [nombre_d_images]
#
# Au premier lancement, les poids (environ 5 Go) sont téléchargés dans $HF_HOME.

set -euo pipefail
cd "$(dirname "$0")/.."

COVERS="${1:-data/covers}"   # quelques dizaines de pochettes {id}.jpg pour commencer
LIMIT="${2:-20}"             # nombre d'images générées par expérience
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

CLIP=data/features/clip_covers.npz

# Vecteurs CLIP des pochettes (script du collègue : ne recalcule que les pochettes nouvelles).
python src/features/extract_clip.py --covers "$COVERS" --out "$CLIP"

# Sans découpage pour l'instant : toutes les pochettes forment l'ensemble « all ».
python src/generation/fake_preds.py --clip_npz "$CLIP" --split all --out_root outputs

# Quelques expériences pour commencer : la vraie, deux dégradées, et les deux extrêmes.
# (fake_oracle contient les mêmes vecteurs que $CLIP : c'est le test oracle.)
for exp in oracle mix_a0.8 mix_a0.5 mean shuffle; do
  python src/generation/generate.py --exp_dir "outputs/fake_$exp" --split all --limit "$LIMIT"
done

echo "Images dans outputs/fake_*/images/"
