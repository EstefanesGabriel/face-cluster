import json
from collections.abc import Callable
from pathlib import Path
from typing import Protocol
from urllib.request import urlretrieve

import cv2
import numpy as np

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

from config import (
    ARQUIVO_EMBEDDINGS,
    ARQUIVO_FACES,
    ARQUIVO_ROSTOS_ALINHADOS,
    MODELO_EMBEDDING,
    PASTA_MODELOS,
)

ARQUIVO_ONNX_SFACE = "face_recognition_sface_2021dec.onnx"
URL_ONNX_SFACE = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)


class ModeloEmbedding(Protocol):
    """Contrato para qualquer modelo gerador de embeddings faciais."""

    nome: str

    def extrair(self, rosto_bgr: np.ndarray) -> np.ndarray:
        """Recebe um rosto alinhado (112, 112, 3) uint8 BGR e retorna um vetor 1D float32."""
        ...


class ModeloSFace:
    """Modelo padrão SFace (OpenCV FaceRecognizerSF — 128 dimensões)."""

    nome = "sface"

    def __init__(self, pasta_modelos: Path = PASTA_MODELOS) -> None:
        caminho = self._garantir_pesos(pasta_modelos)
        self._extrator = cv2.FaceRecognizerSF.create(model=str(caminho), config="")

    @staticmethod
    def _garantir_pesos(pasta_modelos: Path) -> Path:
        pasta_modelos.mkdir(parents=True, exist_ok=True)
        caminho_modelo = pasta_modelos / ARQUIVO_ONNX_SFACE
        if caminho_modelo.is_file():
            return caminho_modelo

        print(f"Baixando modelo {ARQUIVO_ONNX_SFACE}...")
        caminho_temp = caminho_modelo.with_suffix(".onnx.part")
        urlretrieve(URL_ONNX_SFACE, str(caminho_temp))
        caminho_temp.replace(caminho_modelo)
        return caminho_modelo

    def extrair(self, rosto_bgr: np.ndarray) -> np.ndarray:
        rosto_contiguo = np.ascontiguousarray(rosto_bgr, dtype=np.uint8)
        return self._extrator.feature(rosto_contiguo).ravel().astype(np.float32)


# Para adicionar um novo modelo no futuro, crie uma classe com o método `extrair(rosto_bgr)`
# e registre-a neste dicionário:
MODELOS_DISPONIVEIS: dict[str, Callable[[], ModeloEmbedding]] = {
    "sface": ModeloSFace,
}


def criar_modelo_embedding(nome_modelo: str = MODELO_EMBEDDING) -> ModeloEmbedding:
    chave = nome_modelo.strip().lower()
    if chave not in MODELOS_DISPONIVEIS:
        opcoes = ", ".join(sorted(MODELOS_DISPONIVEIS))
        raise ValueError(f"Modelo de embedding '{nome_modelo}' desconhecido. Disponíveis: {opcoes}")
    return MODELOS_DISPONIVEIS[chave]()


class GeradorEmbeddings:
    """Etapa 2: Gera vetores descritores de dimensão dinâmica D usando um ModeloEmbedding plugável."""

    def __init__(
        self,
        modelo: ModeloEmbedding | None = None,
        nome_modelo: str = MODELO_EMBEDDING,
        arquivo_rostos: Path = ARQUIVO_ROSTOS_ALINHADOS,
        arquivo_faces: Path = ARQUIVO_FACES,
        arquivo_embeddings: Path = ARQUIVO_EMBEDDINGS,
    ) -> None:
        self._modelo_injetado = modelo
        self.nome_modelo = nome_modelo
        self.arquivo_rostos = arquivo_rostos
        self.arquivo_faces = arquivo_faces
        self.arquivo_embeddings = arquivo_embeddings

    def _obter_modelo(self) -> ModeloEmbedding:
        if self._modelo_injetado is not None:
            return self._modelo_injetado
        return criar_modelo_embedding(self.nome_modelo)

    def _entradas_existem(self) -> bool:
        return self.arquivo_rostos.is_file() and self.arquivo_faces.is_file()

    @staticmethod
    def _validar_compatibilidade(rostos_mmap: np.ndarray, total_registros: int) -> None:
        compativel = (
            rostos_mmap.ndim == 4
            and rostos_mmap.shape[1:] == (112, 112, 3)
            and len(rostos_mmap) == total_registros
        )
        if not compativel:
            raise ValueError("O arquivo rostos_alinhados.npy está incompatível com faces.json.")

    def _carregar_rostos_validados(self) -> np.ndarray | None:
        if not self._entradas_existem():
            print("Arquivos da Etapa 1 não encontrados. Execute primeiro a Etapa 1 (STEP=1).")
            return None

        total_registros = len(json.loads(self.arquivo_faces.read_text(encoding="utf-8")))
        rostos_mmap = np.load(self.arquivo_rostos, mmap_mode="r", allow_pickle=False)
        self._validar_compatibilidade(rostos_mmap, total_registros)
        return rostos_mmap

    @staticmethod
    def _intervalo_progresso(total: int) -> int:
        if total <= 50:
            return 1
        return 50 if total <= 1000 else 1000

    @staticmethod
    def _extrair_vetor_1d(modelo: ModeloEmbedding, rosto: np.ndarray) -> np.ndarray:
        vetor = np.asarray(modelo.extrair(rosto), dtype=np.float32).ravel()
        if vetor.size == 0:
            raise ValueError("O modelo de embedding retornou um vetor vazio.")
        return vetor

    @staticmethod
    def _exibir_progresso(atual: int, total: int, passo: int) -> None:
        if atual % passo == 0 or atual == total:
            print(f"[{atual}/{total}] embeddings extraídos...")

    def _gravar_embeddings_memmap(
        self,
        rostos_mmap: np.ndarray,
        modelo: ModeloEmbedding,
        caminho_temp: Path,
    ) -> tuple[int, int]:
        total = len(rostos_mmap)
        passo = self._intervalo_progresso(total)
        primeiro_vetor = self._extrair_vetor_1d(modelo, rostos_mmap[0])
        dimensao = int(primeiro_vetor.size)

        embeddings_mmap = np.lib.format.open_memmap(
            caminho_temp,
            mode="w+",
            dtype=np.float32,
            shape=(total, dimensao),
        )
        embeddings_mmap[0] = primeiro_vetor
        self._exibir_progresso(1, total, passo)

        for indice in range(1, total):
            embeddings_mmap[indice] = self._extrair_vetor_1d(modelo, rostos_mmap[indice])
            self._exibir_progresso(indice + 1, total, passo)

        embeddings_mmap.flush()
        return total, dimensao

    def executar(self) -> bool:
        rostos_mmap = self._carregar_rostos_validados()
        if rostos_mmap is None or len(rostos_mmap) == 0:
            return False

        modelo = self._obter_modelo()
        print(f"\n=== Etapa 2: Geração de Embeddings (modelo: {modelo.nome}) ===")

        self.arquivo_embeddings.parent.mkdir(parents=True, exist_ok=True)
        caminho_temp = self.arquivo_embeddings.with_suffix(".npy.tmp")

        try:
            total, dimensao = self._gravar_embeddings_memmap(rostos_mmap, modelo, caminho_temp)
            caminho_temp.replace(self.arquivo_embeddings)
        except Exception:
            caminho_temp.unlink(missing_ok=True)
            raise

        print(f"Embeddings extraídos com sucesso: ({total}, {dimensao})")
        print(f"Arquivo salvo em: {self.arquivo_embeddings}")
        return True
