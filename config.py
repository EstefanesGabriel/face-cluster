import os
from pathlib import Path

from dotenv import load_dotenv

PASTA_PROJETO = Path(__file__).resolve().parent
load_dotenv(PASTA_PROJETO / ".env")


def _caminho(variavel: str, padrao: str) -> Path:
    caminho = Path(os.getenv(variavel, padrao).strip()).expanduser()
    return caminho.resolve() if caminho.is_absolute() else (PASTA_PROJETO / caminho).resolve()


PASTA_IMAGENS = _caminho("INPUT_DIR", "./images")
ARQUIVO_GABARITO = _caminho("GROUND_TRUTH_FILE", "./identity_CelebA.txt")
PASTA_MODELOS = PASTA_PROJETO / "models"
PASTA_RESULTADOS = PASTA_PROJETO / "resultados"

ARQUIVO_FACES = PASTA_RESULTADOS / "faces.json"
ARQUIVO_ROSTOS_ALINHADOS = PASTA_RESULTADOS / "rostos_alinhados.npy"
ARQUIVO_EMBEDDINGS = PASTA_RESULTADOS / "embeddings.npy"
ARQUIVO_CLUSTERS = PASTA_RESULTADOS / "clusters.json"
ARQUIVO_HTML_RESULTADO = PASTA_RESULTADOS / "resultado.html"

ETAPA_EXECUCAO = int(os.getenv("STEP", "0"))
LIMITE_IMAGENS = int(os.getenv("MAX_IMAGES", "0"))
LIMIAR_SIMILARIDADE = float(os.getenv("SIMILARITY_THRESHOLD", "0.52"))
MODELO_EMBEDDING = os.getenv("EMBEDDING_MODEL", "sface").strip().lower()

EXTENSOES_SUPORTADAS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
