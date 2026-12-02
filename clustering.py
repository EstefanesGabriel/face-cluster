import json
from pathlib import Path

import faiss
import networkx as nx
import numpy as np
from chinese_whispers import aggregate_clusters, chinese_whispers

from config import (
    ARQUIVO_CLUSTERS,
    ARQUIVO_EMBEDDINGS,
    ARQUIVO_FACES,
    LIMIAR_SIMILARIDADE,
)

MAX_VIZINHOS_HNSW = 64
CONEXOES_HNSW = 32
EF_HNSW = 64
ITERACOES_CW = 20
SEMENTE_CW = 42
LIMITE_CLUSTERS_RESUMO = 15


class ClusterizadorFaces:
    """Etapa 3: Agrupa embeddings de qualquer dimensão via Faiss HNSW + Chinese Whispers."""

    def __init__(
        self,
        limiar_similaridade: float = LIMIAR_SIMILARIDADE,
        arquivo_embeddings: Path = ARQUIVO_EMBEDDINGS,
        arquivo_faces: Path = ARQUIVO_FACES,
        arquivo_clusters: Path = ARQUIVO_CLUSTERS,
    ) -> None:
        self.limiar_similaridade = limiar_similaridade
        self.arquivo_embeddings = arquivo_embeddings
        self.arquivo_faces = arquivo_faces
        self.arquivo_clusters = arquivo_clusters

    @staticmethod
    def _validar_formato(embeddings: np.ndarray) -> None:
        if embeddings.ndim != 2 or embeddings.shape[1] == 0:
            raise ValueError("Os embeddings devem formar uma matriz 2D não vazia.")

    @staticmethod
    def _validar_valores(vetores: np.ndarray) -> None:
        if not np.isfinite(vetores).all():
            raise ValueError("Existem embeddings com valores inválidos (NaN ou Inf).")
        if np.any(np.linalg.norm(vetores, axis=1) == 0):
            raise ValueError("Existem embeddings com norma igual a zero.")

    @classmethod
    def preparar_embeddings(cls, embeddings: np.ndarray) -> np.ndarray:
        cls._validar_formato(embeddings)
        vetores = np.array(embeddings, dtype=np.float32, copy=True, order="C")
        cls._validar_valores(vetores)
        faiss.normalize_L2(vetores)
        return vetores

    @staticmethod
    def _buscar_vizinhos_hnsw(vetores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        indice = faiss.IndexHNSWFlat(vetores.shape[1], CONEXOES_HNSW, faiss.METRIC_INNER_PRODUCT)
        indice.hnsw.efConstruction = EF_HNSW
        indice.hnsw.efSearch = EF_HNSW
        indice.add(vetores)
        return indice.search(vetores, k)

    @staticmethod
    def _filtrar_arestas_unicas(
        similaridades: np.ndarray,
        vizinhos: np.ndarray,
        limiar: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, k = vizinhos.shape
        origem = np.repeat(np.arange(n, dtype=np.int32), k)
        destino = vizinhos.ravel()
        pesos = similaridades.ravel()
        mascara = (destino >= 0) & (destino != origem) & (pesos >= limiar)

        if not np.any(mascara):
            vazio_i = np.empty(0, dtype=np.int32)
            return vazio_i, vazio_i, np.empty(0, dtype=np.float32)

        u = np.minimum(origem[mascara], destino[mascara])
        v = np.maximum(origem[mascara], destino[mascara])
        w = pesos[mascara]
        ordem = np.lexsort((-w, v, u))
        u, v, w = u[ordem], v[ordem], w[ordem]
        unico = np.r_[True, (u[1:] != u[:-1]) | (v[1:] != v[:-1])]
        return u[unico], v[unico], w[unico]

    @staticmethod
    def _executar_chinese_whispers(
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        total_faces: int,
    ) -> np.ndarray:
        grafo = nx.Graph()
        grafo.add_weighted_edges_from(zip(u.tolist(), v.tolist(), w.tolist()))
        chinese_whispers(grafo, weighting="top", iterations=ITERACOES_CW, seed=SEMENTE_CW)
        clusters_cw = aggregate_clusters(grafo)

        rotulos_brutos = np.full(total_faces, -1, dtype=np.int32)
        for cid, membros in clusters_cw.items():
            if len(membros) >= 2:
                rotulos_brutos[list(membros)] = int(cid)
        return rotulos_brutos

    @staticmethod
    def _ordenar_grupos_positivos(rotulos: np.ndarray) -> list[np.ndarray]:
        grupos: dict[int, list[int]] = {}
        for indice, rotulo in enumerate(rotulos.tolist()):
            if rotulo >= 0:
                grupos.setdefault(rotulo, []).append(indice)

        grupos_validos = [np.asarray(idxs, dtype=np.intp) for idxs in grupos.values()]
        grupos_validos.sort(key=lambda idxs: (-len(idxs), int(idxs[0])))
        return grupos_validos

    @classmethod
    def organizar_e_numerar_grupos(cls, rotulos: np.ndarray) -> tuple[np.ndarray, int]:
        grupos_validos = cls._ordenar_grupos_positivos(rotulos)
        rotulos_finais = np.empty(len(rotulos), dtype=np.int32)

        for proximo_id, membros in enumerate(grupos_validos):
            rotulos_finais[membros] = proximo_id

        inicio_ind = len(grupos_validos)
        indices_individuais = np.flatnonzero(rotulos < 0)
        if len(indices_individuais) > 0:
            rotulos_finais[indices_individuais] = np.arange(
                inicio_ind,
                inicio_ind + len(indices_individuais),
                dtype=np.int32,
            )
        return rotulos_finais, int(len(indices_individuais))

    def agrupar_faces(self, embeddings: np.ndarray) -> tuple[np.ndarray, int]:
        vetores = self.preparar_embeddings(embeddings)
        n = len(vetores)
        if n < 2:
            return np.arange(n, dtype=np.int32), n

        similaridades, vizinhos = self._buscar_vizinhos_hnsw(vetores, min(MAX_VIZINHOS_HNSW, n))
        u, v, w = self._filtrar_arestas_unicas(similaridades, vizinhos, self.limiar_similaridade)
        if len(w) == 0:
            return np.arange(n, dtype=np.int32), n

        rotulos_brutos = self._executar_chinese_whispers(u, v, w, n)
        return self.organizar_e_numerar_grupos(rotulos_brutos)

    @staticmethod
    def _imprimir_maiores_clusters(grupos: np.ndarray, quantidades: np.ndarray) -> int:
        exibidos = 0
        for grupo, quantidade in zip(grupos.tolist(), quantidades.tolist()):
            if quantidade > 1 and exibidos < LIMITE_CLUSTERS_RESUMO:
                print(f"Cluster {grupo:03d}: {quantidade} face(s)")
                exibidos += 1
        return exibidos

    def exibir_resumo_grupos(
        self,
        total_faces: int,
        rotulos: np.ndarray,
        quantidade_individuais: int,
    ) -> int:
        grupos, quantidades = np.unique(rotulos, return_counts=True)
        grupos_multiplos = len(grupos) - quantidade_individuais

        print(f"Faces processadas: {total_faces}")
        print(f"Limiar de similaridade (SIMILARITY_THRESHOLD): {self.limiar_similaridade:.2f}")
        print(f"Clusters com 2+ faces (Chinese Whispers): {grupos_multiplos}")
        print(f"Faces individuais (1 face): {quantidade_individuais}")
        print(f"Total de grupos na saída: {len(grupos)}")

        exibidos = self._imprimir_maiores_clusters(grupos, quantidades)
        restantes = grupos_multiplos - exibidos
        if restantes > 0:
            print(f"... e mais {restantes} cluster(s) com 2+ faces.")
        return len(grupos)

    @staticmethod
    def _validar_indice_unico(idx: int, total: int, ja_ocupado: str) -> None:
        if not (0 <= idx < total) or ja_ocupado:
            raise ValueError("Índices inválidos ou duplicados em faces.json.")

    @classmethod
    def _mapear_imagens_por_indice(cls, registros: list[dict], total: int) -> list[str]:
        if len(registros) != total:
            raise ValueError("Os registros de faces.json não correspondem aos rótulos de embeddings.")

        imagens_por_indice = [""] * total
        for item in registros:
            idx = int(item["indice_embedding"])
            cls._validar_indice_unico(idx, total, imagens_por_indice[idx])
            imagens_por_indice[idx] = item["imagem"]
        return imagens_por_indice

    @staticmethod
    def _construir_dicionarios_grupos(rotulos: np.ndarray, imagens_por_indice: list[str]) -> list[dict]:
        membros_por_grupo: dict[int, list[int]] = {}
        for indice, grupo in enumerate(rotulos.tolist()):
            membros_por_grupo.setdefault(grupo, []).append(indice)

        grupos_saida = []
        for grupo in sorted(membros_por_grupo):
            membros = membros_por_grupo[grupo]
            imagens = [imagens_por_indice[i] for i in membros]
            grupos_saida.append({
                "grupo": grupo,
                "quantidade": len(imagens),
                "indices": membros,
                "imagens": imagens,
            })
        return grupos_saida

    @staticmethod
    def _salvar_json_atomico(dados: dict, destino: Path) -> None:
        caminho_temp = destino.with_suffix(".json.tmp")
        with caminho_temp.open("w", encoding="utf-8") as arquivo:
            json.dump(dados, arquivo, ensure_ascii=False, separators=(",", ":"))
        caminho_temp.replace(destino)

    def salvar_clusters(
        self,
        registros: list[dict],
        rotulos: np.ndarray,
        quantidade_individuais: int,
    ) -> dict:
        self.arquivo_clusters.parent.mkdir(parents=True, exist_ok=True)
        imagens_por_indice = self._mapear_imagens_por_indice(registros, len(rotulos))
        grupos_saida = self._construir_dicionarios_grupos(rotulos, imagens_por_indice)
        grupos_multiplos = len(grupos_saida) - quantidade_individuais

        dados_clusters = {
            "total_faces": len(registros),
            "total_grupos": len(grupos_saida),
            "grupos_multiplos": grupos_multiplos,
            "grupos_hdbscan": grupos_multiplos,
            "grupos_individuais": quantidade_individuais,
            "grupos": grupos_saida,
        }
        self._salvar_json_atomico(dados_clusters, self.arquivo_clusters)
        return dados_clusters

    def _entradas_existem(self) -> bool:
        return self.arquivo_embeddings.is_file() and self.arquivo_faces.is_file()

    def executar(self) -> bool:
        print("\n=== Etapa 3: Clusterização de Faces (Faiss HNSW + Chinese Whispers) ===")
        if not self._entradas_existem():
            print("Arquivos de entrada não encontrados. Execute primeiro as Etapas 1 e 2.")
            return False

        embeddings = np.load(self.arquivo_embeddings, mmap_mode="r", allow_pickle=False)
        registros = json.loads(self.arquivo_faces.read_text(encoding="utf-8"))

        rotulos, quantidade_individuais = self.agrupar_faces(embeddings)
        self.exibir_resumo_grupos(len(embeddings), rotulos, quantidade_individuais)
        self.salvar_clusters(registros, rotulos, quantidade_individuais)

        print(f"\nClusters salvos (sem cópia de imagens) em: {self.arquivo_clusters}")
        return True
