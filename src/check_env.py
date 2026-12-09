"""Étape 0 : vérifie que la machine est prête pour construire le dataset.

Lancer depuis la racine du dépôt :  python src/check_env.py
Ne modifie rien, se contente d'afficher un diagnostic.
"""
import importlib
import os
import shutil
import sys
import urllib.request

OK, KO = "✅", "❌"

# 1. Version de Python
print(f"{OK if sys.version_info >= (3, 9) else KO} Python {sys.version.split()[0]} (3.9 minimum)")

# 2. Bibliothèques installées
for module in ["pandas", "pyarrow", "huggingface_hub", "tqdm", "dotenv",
               "requests", "PIL", "imagehash", "librosa", "soundfile", "sklearn"]:
    try:
        importlib.import_module(module)
        print(f"{OK} {module}")
    except ImportError:
        print(f"{KO} {module} manquant -> pip install -r requirements.txt")

# 3. Fichier .env et dossier de données
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
data_dir = os.environ.get("DATA_DIR", "./data")
os.makedirs(data_dir, exist_ok=True)
free_gb = shutil.disk_usage(data_dir).free / 1e9
print(f"{OK if free_gb > 50 else KO} {free_gb:.0f} Go libres dans {os.path.abspath(data_dir)} (viser > 50 Go)")
has_key = bool(os.environ.get("JAMENDO_CLIENT_ID"))
print(f"{OK if has_key else '⏳'} clé Jamendo {'présente' if has_key else 'absente (pas bloquant avant l étape 6)'}")

# 4. Accès réseau : certaines machines de calcul n'ont pas internet
for name, url in [("Hugging Face", "https://huggingface.co"),
                  ("Jamendo API", "https://api.jamendo.com/v3.0/"),
                  ("Jamendo images", "https://usercontent.jamendo.com")]:
    try:
        urllib.request.urlopen(url, timeout=10)
        print(f"{OK} accès à {name}")
    except Exception as e:
        # Une erreur HTTP (400, 404…) veut dire que le serveur a répondu : le réseau marche
        reachable = hasattr(e, "code")
        print(f"{OK if reachable else KO} accès à {name}" + ("" if reachable else f" : {e}"))

# 5. GPU (pas nécessaire pour le dataset, mais autant savoir)
if shutil.which("nvidia-smi"):
    os.system("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
else:
    print("ℹ️  nvidia-smi introuvable (normal si on n'est pas sur la machine GPU)")