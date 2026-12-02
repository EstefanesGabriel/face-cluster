import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from npy_append_array import NpyAppendArray
from uniface import set_cache_dir
from uniface.constants import SCRFDWeights
from uniface.detection import SCRFD
from uniface.face_utils import face_alignment

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

from config import (
    ARQUIVO_FACES,
    ARQUIVO_ROSTOS_ALINHADOS,
    EXTENSOES_SUPORTADAS,
    LIMITE_IMAGENS,
    PASTA_IMAGENS,
    PASTA_MODELOS,
    PASTA_PROJETO,
)

TAMANHO_MINIMO_FACE = 30.0
PESO_CENTRALIDADE = 0.6


@dataclass
class EstatisticasDeteccao:
    registros: list[dict] = field(default_factory=list)
    selecionadas_multiplas: int = 0
    descartadas_sem_face: int = 0
    erros_leitura: int = 0


class DetectorFaces:
    """Etapa 1: Detecta a face dominante (maior e mais central) e grava recortes 112x112."""

    def __init__(
        self,
        pasta_imagens: Path = PASTA_IMAGENS,
        limite_imagens: int = LIMITE_IMAGENS,
        arquivo_faces: Path = ARQUIVO_FACES,
        arquivo_rostos: Path = ARQUIVO_ROSTOS_ALINHADOS,
        pasta_modelos: Path = PASTA_MODELOS,
    ) -> None:
        self.pasta_imagens = pasta_imagens
        self.limite_imagens = limite_imagens
        self.arquivo_faces = arquivo_faces
        self.arquivo_rostos = arquivo_rostos
        self.pasta_modelos = pasta_modelos

    def carregar_detector(self) -> SCRFD:
        self.pasta_modelos.mkdir(parents=True, exist_ok=True)
        set_cache_dir(str(self.pasta_modelos))
        return SCRFD(
            model_name=SCRFDWeights.SCRFD_10G_KPS,
            confidence_threshold=0.5,
            nms_threshold=0.4,
        )

    @staticmethod
    def ler_imagem(caminho: Path) -> np.ndarray:
        dados = np.fromfile(caminho, dtype=np.uint8)
        imagem = cv2.imdecode(dados, cv2.IMREAD_COLOR)
        if imagem is None:
            raise ValueError(f"Não foi possível carregar a imagem: {caminho}")
        return imagem

    @staticmethod
    def _face_tem_tamanho_minimo(bbox: np.ndarray) -> bool:
        largura = float(bbox[2] - bbox[0])
        altura = float(bbox[3] - bbox[1])
        return largura >= TAMANHO_MINIMO_FACE and altura >= TAMANHO_MINIMO_FACE

    @staticmethod
    def _pontuar_dominancia_face(bbox: np.ndarray, largura_img: int, altura_img: int) -> float:
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        centro_x, centro_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        meio_x, meio_y = largura_img / 2.0, altura_img / 2.0
        dist_rel = np.hypot(centro_x - meio_x, centro_y - meio_y) / max(1.0, np.hypot(meio_x, meio_y))
        return float(area * (1.0 - PESO_CENTRALIDADE * dist_rel))

    @classmethod
    def selecionar_face_dominante(
        cls,
        faces: list,
        largura_img: int,
        altura_img: int,
    ) -> tuple[object | None, int]:
        validas = [face for face in faces if cls._face_tem_tamanho_minimo(face.bbox)]
        if not validas:
            return None, 0
        dominante = max(
            validas,
            key=lambda face: cls._pontuar_dominancia_face(face.bbox, largura_img, altura_img),
        )
        return dominante, len(validas)

    @staticmethod
    def _filtrar_imagens_diretorio(pasta_raiz: str, nomes_arquivos: list[str]) -> list[Path]:
        return [
            Path(pasta_raiz) / nome
            for nome in sorted(nomes_arquivos)
            if os.path.splitext(nome)[1].lower() in EXTENSOES_SUPORTADAS
        ]

    def listar_imagens(self) -> list[Path]:
        if not self.pasta_imagens.is_dir():
            return []

        caminhos: list[Path] = []
        for pasta_raiz, subpastas, arquivos in os.walk(self.pasta_imagens):
            subpastas.sort()
            caminhos.extend(self._filtrar_imagens_diretorio(pasta_raiz, arquivos))
            if 0 < self.limite_imagens <= len(caminhos):
                return caminhos[: self.limite_imagens]
        return caminhos

    @staticmethod
    def _formatar_caminho_origem(caminho: Path) -> str:
        try:
            return caminho.relative_to(PASTA_PROJETO).as_posix()
        except ValueError:
            return caminho.resolve().as_posix()

    @staticmethod
    def _intervalo_progresso(total: int) -> int:
        if total <= 50:
            return 1
        return 50 if total <= 1000 else 1000

    @staticmethod
    def _criar_registro_face(indice: int, origem: str, face) -> dict:
        x1, y1, x2, y2 = [float(v) for v in face.bbox[:4]]
        return {
            "indice_embedding": indice,
            "imagem": origem,
            "coordenadas": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
            "confianca": round(float(face.confidence), 4),
        }

    def _detectar_rosto_dominante(
        self,
        caminho: Path,
        detector: SCRFD,
    ) -> tuple[object | None, np.ndarray | None, int]:
        imagem = self.ler_imagem(caminho)
        altura_img, largura_img = imagem.shape[:2]
        dominante, qtd_validas = self.selecionar_face_dominante(
            detector.detect(imagem), largura_img, altura_img
        )
        if dominante is None:
            return None, None, 0
        rosto_112, _ = face_alignment(imagem, dominante.landmarks, image_size=112)
        return dominante, np.ascontiguousarray(rosto_112, dtype=np.uint8), qtd_validas

    def _processar_imagem(
        self,
        numero: int,
        total_imagens: int,
        caminho: Path,
        detector: SCRFD,
        gravador_npy: NpyAppendArray,
        estatisticas: EstatisticasDeteccao,
    ) -> None:
        origem = self._formatar_caminho_origem(caminho)
        try:
            face, rosto_112, qtd_validas = self._detectar_rosto_dominante(caminho, detector)
        except (ValueError, OSError, cv2.error) as erro:
            estatisticas.erros_leitura += 1
            if estatisticas.erros_leitura <= 10:
                print(f"[{numero}/{total_imagens}] Erro em {origem}: {erro}")
            return

        if face is None:
            estatisticas.descartadas_sem_face += 1
            return

        if qtd_validas > 1:
            estatisticas.selecionadas_multiplas += 1

        estatisticas.registros.append(
            self._criar_registro_face(len(estatisticas.registros), origem, face)
        )
        gravador_npy.append(rosto_112[np.newaxis, ...])

    @staticmethod
    def _exibir_progresso(
        numero: int,
        total: int,
        estatisticas: EstatisticasDeteccao,
        passo: int,
    ) -> None:
        if numero % passo != 0 and numero != total:
            return
        print(
            f"[{numero}/{total}] alinhadas: {len(estatisticas.registros)} "
            f"(dominante em múltiplas: {estatisticas.selecionadas_multiplas}) | "
            f"0 faces: {estatisticas.descartadas_sem_face}"
        )

    def _executar_lote(
        self,
        caminhos: list[Path],
        detector: SCRFD,
        caminho_npy_temp: Path,
    ) -> EstatisticasDeteccao:
        estatisticas = EstatisticasDeteccao()
        total = len(caminhos)
        passo = self._intervalo_progresso(total)

        with NpyAppendArray(caminho_npy_temp, delete_if_exists=True) as gravador_npy:
            for numero, caminho in enumerate(caminhos, start=1):
                self._processar_imagem(numero, total, caminho, detector, gravador_npy, estatisticas)
                self._exibir_progresso(numero, total, estatisticas, passo)
        return estatisticas

    @staticmethod
    def _exibir_resumo(total_imagens: int, estatisticas: EstatisticasDeteccao) -> None:
        print("\n--- Resumo da Etapa 1 (Detecção e Alinhamento) ---")
        print(f"Imagens analisadas: {total_imagens}")
        print(f"Faces válidas alinhadas (1 por imagem): {len(estatisticas.registros)}")
        print(f"Imagens com 2+ faces (face dominante selecionada): {estatisticas.selecionadas_multiplas}")
        print(f"Imagens descartadas (0 faces): {estatisticas.descartadas_sem_face}")
        if estatisticas.erros_leitura:
            print(f"Imagens com erro de leitura: {estatisticas.erros_leitura}")

    @staticmethod
    def _salvar_json_atomico(dados: object, destino: Path) -> None:
        caminho_temp = destino.with_suffix(".json.tmp")
        with caminho_temp.open("w", encoding="utf-8") as arquivo:
            json.dump(dados, arquivo, ensure_ascii=False, indent=2)
        caminho_temp.replace(destino)

    def executar(self) -> bool:
        print("\n=== Etapa 1: Detecção e Alinhamento de Faces ===")
        caminhos = self.listar_imagens()
        if not caminhos:
            print(f"Nenhuma imagem encontrada em: {self.pasta_imagens}")
            return False

        print(f"Processando {len(caminhos)} imagem(ns) de {self.pasta_imagens}...")
        detector = self.carregar_detector()
        self.arquivo_rostos.parent.mkdir(parents=True, exist_ok=True)
        caminho_npy_temp = self.arquivo_rostos.with_suffix(".npy.tmp")

        estatisticas = self._executar_lote(caminhos, detector, caminho_npy_temp)
        self._exibir_resumo(len(caminhos), estatisticas)

        if not estatisticas.registros:
            caminho_npy_temp.unlink(missing_ok=True)
            print("Nenhuma face válida encontrada. Os arquivos em resultados/ não foram atualizados.")
            return False

        caminho_npy_temp.replace(self.arquivo_rostos)
        self._salvar_json_atomico(estatisticas.registros, self.arquivo_faces)
        print(f"Metadados salvos em: {self.arquivo_faces}")
        print(f"Rostos alinhados salvos em: {self.arquivo_rostos} ({len(estatisticas.registros)}, 112, 112, 3)")
        return True
