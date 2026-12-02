import gc
import sys

from clustering import ClusterizadorFaces
from config import ETAPA_EXECUCAO
from detection import DetectorFaces
from embeddings import GeradorEmbeddings
from export import ExportadorResultado

ETAPAS = {
    1: DetectorFaces,
    2: GeradorEmbeddings,
    3: ClusterizadorFaces,
    4: ExportadorResultado,
}


def resolver_etapa() -> int:
    etapa = int(sys.argv[1]) if len(sys.argv) > 1 else ETAPA_EXECUCAO
    if etapa not in (0, *ETAPAS):
        raise ValueError("Etapa inválida. Escolha: 0 (todas), 1, 2, 3 ou 4.")
    return etapa


def executar_pipeline(etapa: int) -> None:
    sequencia = tuple(ETAPAS.values()) if etapa == 0 else (ETAPAS[etapa],)
    for classe_etapa in sequencia:
        if not classe_etapa().executar():
            return
        gc.collect()


def main() -> None:
    executar_pipeline(resolver_etapa())


if __name__ == "__main__":
    main()
