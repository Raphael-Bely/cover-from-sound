#!/usr/bin/env bash
# Passer d'un clone commun à un clone par personne + un dossier shared/ pour les données.
#
#   /data1/ia_musique_rbely_tabeille_vblais/
#     shared/data/{audio,covers,metadata,features,reports}   données (une seule copie)
#     shared/outputs/                                        images générées, vecteurs prédits
#     rbely/cover-from-sound/      clone de rbely      data/audio -> shared/data/audio, ...
#     rbely/hf_cache/              cache Hugging Face de rbely (HF_HOME)
#     tabeille001/...              idem pour tabeille001   (data/ids et data/genre_map.csv restent dans git)
#     vblais/...                   idem pour vblais
#     .venv_musique/  tools/       venv commun, setfacl
#
# Les scripts utilisent des chemins relatifs (data/..., outputs/...) : aucun code à changer,
# les liens symboliques suffisent. Les droits passent par des ACL : chaque fichier créé dans
# shared/ est lisible et modifiable par les trois, quel que soit son créateur.
# Les caches Hugging Face restent personnels (HF_HOME=.../$USER/hf_cache) : les verrous
# d'un cache partagé posent des problèmes de droits.
#
# Étapes, dans l'ordre :
#   bash scripts/setup_shared.sh check   # tout le monde peut lancer : état, propriétaires, processus en cours
#   bash scripts/setup_shared.sh grant   # CHAQUE personne qui a créé des fichiers (au moins rbely et tabeille001)
#   bash scripts/setup_shared.sh move    # une seule personne, quand plus rien ne tourne
#   bash scripts/setup_shared.sh clone   # chaque personne, pour créer son propre clone
set -euo pipefail

ROOT=${ROOT:-/data1/ia_musique_rbely_tabeille_vblais}
OLD=$ROOT/cover-from-sound          # le clone commun actuel
SHARED=$ROOT/shared
read -ra MEMBERS <<< "${MEMBERS:-rbely tabeille001 vblais}"
ACL=$(printf 'u:%s:rwX,' "${MEMBERS[@]}"); ACL=${ACL%,}
# setfacl n'est pas installé sur DeepEIRB : on utilise la copie extraite du paquet Ubuntu, voir « check »
export PATH="$ROOT/tools/acl/usr/bin:$PATH"
DEFAULT_ACL=$(printf 'd:u:%s:rwX,' "${MEMBERS[@]}"); DEFAULT_ACL=${DEFAULT_ACL%,}
BUSY='04_download|extract_clip|extract_mert|0[5-7]_|generate\.py|oracle_test'

die() { echo "ERREUR : $*" >&2; exit 1; }

running() { pgrep -af "python.*($BUSY)" | grep -v pgrep || true; }

# Donne les droits aux trois membres sur MES fichiers (on ne peut changer l'ACL que de ses propres fichiers).
grant_mine() {
    local d=$1
    [ -e "$d" ] || return 0
    find "$d" -user "$USER" -exec setfacl -m "$ACL" {} + || echo "  (des erreurs ci-dessus pour $d)"
    find "$d" -user "$USER" -type d -exec setfacl -m "$DEFAULT_ACL" {} + || true
}

case "${1:-}" in
check)
    echo "== Moi : $(id)"
    command -v setfacl >/dev/null || die "setfacl introuvable. Le récupérer sans être root :
  mkdir -p $ROOT/tools && cd $ROOT/tools && apt-get download acl && dpkg -x acl_*.deb acl"
    t=$(mktemp -p "$ROOT"); setfacl -m "u:$USER:rw" "$t" && echo "== ACL : OK sur /data1"; rm -f "$t"
    echo "== Place occupée"
    du -sh "$OLD"/data/* "$OLD"/outputs 2>/dev/null || true
    echo "== Propriétaires des fichiers de $OLD/data et outputs (nombre de fichiers)"
    { find "$OLD/data" "$OLD/outputs" -printf '%u\n' 2>/dev/null || true; } | sort | uniq -c
    echo "== Fichiers d'autres personnes que je ne peux pas modifier"
    { find "$OLD/data" "$OLD/outputs" ! -user "$USER" ! -writable -printf '%u %p\n' 2>/dev/null || true; } | head -5
    echo "== Calculs en cours (tous utilisateurs)"
    r=$(running); [ -n "$r" ] && echo "$r" || echo "aucun"
    ;;
grant)
    command -v setfacl >/dev/null || die "setfacl introuvable : lancer d'abord « check »"
    for d in "$OLD/data" "$OLD/outputs" "$SHARED" "$ROOT/hf_cache"; do
        echo "Droits pour ${MEMBERS[*]} sur mes fichiers de $d"
        grant_mine "$d"
    done
    echo "Fait."
    ;;
move)
    r=$(running); [ -z "$r" ] || die "des calculs tournent encore, attendre qu'ils finissent :
$r"
    [ -d "$OLD/data" ] || die "$OLD/data introuvable"
    mkdir -p "$SHARED/data" "$SHARED/outputs"
    grant_mine "$SHARED"
    # Tout ce qui est dans data/ sauf ce qui est suivi par git
    for entry in "$OLD"/data/*; do
        name=$(basename "$entry")
        case "$name" in ids|genre_map.csv) continue ;; esac
        [ -L "$entry" ] && continue
        [ -e "$SHARED/data/$name" ] && die "$SHARED/data/$name existe déjà : fusionner à la main"
        echo "data/$name -> shared/data/$name"
        mv "$entry" "$SHARED/data/" || die "mv refusé : le propriétaire de $entry doit d'abord lancer « grant »"
        ln -s "$SHARED/data/$name" "$entry"
    done
    if [ -d "$OLD/outputs" ] && [ ! -L "$OLD/outputs" ]; then
        for entry in "$OLD"/outputs/*; do
            [ -e "$entry" ] || continue
            echo "outputs/$(basename "$entry") -> shared/outputs/"
            mv "$entry" "$SHARED/outputs/" || die "mv refusé : le propriétaire de $entry doit d'abord lancer « grant »"
        done
        rmdir "$OLD/outputs" && ln -s "$SHARED/outputs" "$OLD/outputs"
    fi
    echo "Fait. L'ancien clone $OLD pointe aussi vers shared/ : il marche encore le temps de la transition."
    ;;
clone)
    [ -d "$SHARED/data" ] || die "lancer d'abord « move »"
    ssh -T git@github.com 2>&1 | grep -q "successfully authenticated" \
        || [ -n "${REPO_URL:-}" ] || die "pas d'accès SSH à GitHub : ajouter une clé (voir ssh -T git@github.com)"
    me=$ROOT/$USER/cover-from-sound
    [ -e "$me" ] && die "$me existe déjà"
    url=${REPO_URL:-git@github.com:Raphael-Bely/cover-from-sound.git}
    mkdir -p "$ROOT/$USER"
    git clone "$url" "$me"
    git -C "$me" config core.fileMode false
    for entry in "$SHARED"/data/*; do
        ln -s "$entry" "$me/data/$(basename "$entry")"
    done
    ln -s "$SHARED/outputs" "$me/outputs"
    echo "Clone prêt : $me"
    ls -l "$me/data"
    echo "À ajouter dans ~/.bashrc :"
    echo "  export HF_HOME=$ROOT/$USER/hf_cache"
    echo "  alias musique='cd $me && source $ROOT/.venv_musique/bin/activate'"
    ;;
*)
    sed -n '2,21p' "$0"; exit 1 ;;
esac
