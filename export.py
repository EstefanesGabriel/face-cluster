import json
import os
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, eye, hstack
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from sklearn.metrics.cluster import contingency_matrix, pair_confusion_matrix

from config import (
    ARQUIVO_CLUSTERS,
    ARQUIVO_GABARITO,
    ARQUIVO_HTML_RESULTADO,
    PASTA_PROJETO,
)

STATUS_SEM_GABARITO = -1
STATUS_ERRADA = 0
STATUS_FRAGMENTADA = 1
STATUS_CORRETA = 2


@dataclass
class ObservacoesGabarito:
    contagem_global: dict[str, int] = field(default_factory=dict)
    grupos_todos: list[int] = field(default_factory=list)
    ids_todos: list[str] = field(default_factory=list)
    grupos_multi: list[int] = field(default_factory=list)
    ids_multi: list[str] = field(default_factory=list)


ESTILOS_CSS = """
    body { font-family: system-ui, -apple-system, sans-serif; background: #f4f5f7; color: #1f2937; margin: 0; padding: 24px; }
    header { background: #ffffff; border: 1px solid #d1d5db; border-radius: 8px; padding: 16px 20px; margin-bottom: 24px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 16px; position: sticky; top: 12px; z-index: 10; box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05); }
    header h1 { margin: 0 0 6px 0; font-size: 22px; }
    header p { margin: 0; color: #4b5563; font-size: 14px; }
    .resumo-gabarito { margin-top: 8px !important; display: flex; flex-wrap: wrap; gap: 8px; }
    .tag-resumo { font-size: 12px; font-weight: 600; padding: 3px 9px; border-radius: 999px; }
    .tag-resumo.metrica { background: #eff6ff; color: #1d4ed8; border: 1px solid #93c5fd; }
    .tag-resumo.verde { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .tag-resumo.amarela { background: #fef9c3; color: #854d0e; border: 1px solid #fde047; }
    .tag-resumo.vermelha { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
    .controles { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
    .controles input[type="search"], .controles select { border: 1px solid #d1d5db; border-radius: 6px; padding: 7px 12px; font-size: 13px; background: #ffffff; color: #1f2937; }
    .controles input[type="search"] { min-width: 230px; }
    .controles label { font-size: 13px; color: #374151; display: flex; align-items: center; gap: 6px; cursor: pointer; }
    .cluster { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px 20px; margin-bottom: 20px; }
    .cluster h2 { margin: 0 0 14px 0; padding-bottom: 8px; border-bottom: 1px solid #e5e7eb; font-size: 17px; display: flex; flex-wrap: wrap; align-items: baseline; gap: 10px; }
    .cluster h2 small { font-weight: normal; color: #6b7280; font-size: 13px; }
    .subtitulo-gabarito { font-size: 12px; font-weight: 600; padding: 2px 8px; border-radius: 4px; background: #f3f4f6; color: #374151; }
    .grade { display: flex; flex-wrap: wrap; gap: 12px; }
    .foto { display: flex; flex-direction: column; align-items: center; background: #f9fafb; border: 2px solid #d1d5db; border-radius: 8px; padding: 6px; width: 120px; box-sizing: border-box; }
    .foto.st-correta { border: 3px solid #16a34a; background: #f0fdf4; }
    .foto.st-fragmentada { border: 3px solid #eab308; background: #fefce8; }
    .foto.st-errada { border: 3px solid #dc2626; background: #fef2f2; }
    .foto img { width: 106px; height: 130px; object-fit: cover; border-radius: 4px; display: block; background: #e5e7eb; }
    .nome-arquivo { margin-top: 5px; font-size: 11px; font-weight: 600; color: #374151; word-break: break-all; text-align: center; }
    .badge-id { margin-top: 3px; font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 4px; }
    .st-correta .badge-id { background: #dcfce7; color: #166534; }
    .st-fragmentada .badge-id { background: #fef08a; color: #854d0e; }
    .st-errada .badge-id { background: #fee2e2; color: #991b1b; }
    .btn-acao { background: #2563eb; color: #ffffff; border: none; border-radius: 6px; padding: 9px 16px; font-size: 13px; font-weight: 600; cursor: pointer; }
    .btn-secundario { background: #f3f4f6; color: #1f2937; border: 1px solid #d1d5db; border-radius: 6px; padding: 8px 12px; font-size: 12px; cursor: pointer; align-self: center; }
    #rodape-paginacao { text-align: center; padding: 20px 0 36px; }
"""

SCRIPT_JS = """
    const DADOS = JSON.parse(document.getElementById('dados-clusters').textContent);
    const LOTE_CLUSTERS = 50;
    const LIMITE_FOTOS_INICIAL = 40;

    const container = document.getElementById('lista-clusters');
    const btnMais = document.getElementById('btn-carregar-mais');
    const campoBusca = document.getElementById('campo-busca');
    const filtroStatus = document.getElementById('filtro-status');
    const chkIndividuais = document.getElementById('chk-individuais');

    let gruposFiltrados = [];
    let cursor = 0;

    function formatarClusterId(id) {
      return String(id).padStart(3, '0');
    }

    function obterEstiloEDicaFoto(nomeArquivo, status, idReal, idRef, refPrinc, ehIndividual) {
      const refTxt = refPrinc >= 0 ? `Cluster ${formatarClusterId(refPrinc)}` : 'outro grupo';
      if (status === 2) {
        const msg = ehIndividual ? `Correta (única foto da ID ${idReal} na execução)` : `Correta (ID ${idReal})`;
        return [' st-correta', msg];
      }
      if (status === 1) {
        return [' st-fragmentada', `Fragmento da ID ${idReal} (principal: ${refTxt})`];
      }
      if (status === 0) {
        if (ehIndividual) return [' st-errada', `Isolada indevidamente: ID ${idReal} (${refTxt})`];
        if (idRef) return [' st-errada', `Intrusa: ID ${idReal} dentro do grupo da ID ${idRef}`];
        return [' st-errada', `Agrupamento incorreto (ID ${idReal} sem pares no cluster)`];
      }
      return ['', nomeArquivo];
    }

    function criarCartaoFoto(itemFoto, idRef, refPrinc, ehIndividual) {
      const [idxPasta, nomeArquivo, status, idReal] = itemFoto;
      const uri = DADOS.pastas[idxPasta] + encodeURIComponent(nomeArquivo);
      const [classeStatus, dica] = obterEstiloEDicaFoto(nomeArquivo, status, idReal, idRef, refPrinc, ehIndividual);

      const div = document.createElement('div');
      div.className = 'foto' + classeStatus;
      div.title = dica;

      const link = document.createElement('a');
      link.href = uri;
      link.target = '_blank';

      const img = document.createElement('img');
      img.src = uri;
      img.alt = nomeArquivo;
      img.loading = 'lazy';
      link.appendChild(img);

      const legenda = document.createElement('span');
      legenda.className = 'nome-arquivo';
      legenda.textContent = nomeArquivo;

      div.appendChild(link);
      div.appendChild(legenda);

      if (idReal) {
        const badge = document.createElement('span');
        badge.className = 'badge-id';
        badge.textContent = `ID ${idReal}`;
        div.appendChild(badge);
      }
      return div;
    }

    function montarTextoSubtitulo(fotos, tipoCluster, idRef, refPrinc) {
      const cont = { 2: 0, 1: 0, 0: 0 };
      for (const f of fotos) if (cont[f[2]] !== undefined) cont[f[2]]++;
      const dest = refPrinc >= 0 ? `Cluster ${formatarClusterId(refPrinc)}` : 'nenhum';

      if (fotos.length === 1) {
        return tipoCluster === 2 ? `ID ${idRef} — única foto na execução` : `ID ${idRef} — isolada (principal: ${dest})`;
      }
      if (tipoCluster === 2) {
        return `Gabarito: ID ${idRef} | ${cont[2]} correta(s)` + (cont[0] ? `, ${cont[0]} errada(s)` : '');
      }
      if (tipoCluster === 1) {
        return `Fragmento da ID ${idRef} (principal: ${dest}) | ${cont[1]} amarela(s)` + (cont[0] ? `, ${cont[0]} errada(s)` : '');
      }
      return `Sem encaixe válido (${cont[0]} errada(s))`;
    }

    function criarSecaoCluster(registro) {
      const [grupoId, fotos, tipoCluster, idRef, refPrinc] = registro;
      const ehIndividual = fotos.length === 1;
      const secao = document.createElement('section');
      secao.className = 'cluster';

      const titulo = document.createElement('h2');
      titulo.innerHTML = `<span>Cluster ${formatarClusterId(grupoId)} <small>(${fotos.length} imagem(ns))</small></span>`;

      if (DADOS.tem_gabarito && tipoCluster !== -1) {
        const info = document.createElement('span');
        info.className = 'subtitulo-gabarito';
        info.textContent = montarTextoSubtitulo(fotos, tipoCluster, idRef, refPrinc);
        titulo.appendChild(info);
      }
      secao.appendChild(titulo);

      const grade = document.createElement('div');
      grade.className = 'grade';
      const inicial = Math.min(fotos.length, LIMITE_FOTOS_INICIAL);
      for (let i = 0; i < inicial; i++) {
        grade.appendChild(criarCartaoFoto(fotos[i], idRef, refPrinc, ehIndividual));
      }

      if (fotos.length > inicial) {
        const btnExpandir = document.createElement('button');
        btnExpandir.className = 'btn-secundario';
        btnExpandir.textContent = `+ Mostrar mais ${fotos.length - inicial} foto(s)`;
        btnExpandir.onclick = () => {
          btnExpandir.remove();
          const frag = document.createDocumentFragment();
          for (let i = inicial; i < fotos.length; i++) {
            frag.appendChild(criarCartaoFoto(fotos[i], idRef, refPrinc, ehIndividual));
          }
          grade.appendChild(frag);
        };
        grade.appendChild(btnExpandir);
      }

      secao.appendChild(grade);
      return secao;
    }

    function renderizarProximoLote() {
      const fim = Math.min(cursor + LOTE_CLUSTERS, gruposFiltrados.length);
      const frag = document.createDocumentFragment();
      for (let i = cursor; i < fim; i++) frag.appendChild(criarSecaoCluster(gruposFiltrados[i]));
      container.appendChild(frag);
      cursor = fim;
      btnMais.style.display = cursor < gruposFiltrados.length ? 'inline-block' : 'none';
      btnMais.textContent = `Carregar mais clusters (${cursor} de ${gruposFiltrados.length})`;
    }

    function correspondeStatus(fotos, modoStatus) {
      if (modoStatus === 'erros') return fotos.some((f) => f[2] === 0);
      if (modoStatus === 'fragmentos') return fotos.some((f) => f[2] === 1);
      if (modoStatus === 'corretos') return fotos.every((f) => f[2] === 2);
      return true;
    }

    function correspondeBusca(grupoId, fotos, termo) {
      if (!termo) return true;
      if (termo.startsWith('id:')) {
        const alvo = termo.slice(3).trim();
        return fotos.some((f) => f[3].toLowerCase() === alvo);
      }
      if (`cluster ${formatarClusterId(grupoId)}`.includes(termo)) return true;
      return fotos.some((f) => f[1].toLowerCase().includes(termo) || (`id ${f[3]}`).toLowerCase() === termo);
    }

    function aplicarFiltros() {
      const termo = campoBusca.value.trim().toLowerCase();
      const ocultarInd = chkIndividuais.checked;
      const modoStatus = filtroStatus ? filtroStatus.value : 'todos';

      gruposFiltrados = DADOS.grupos.filter(([grupoId, fotos]) => {
        if (ocultarInd && fotos.length === 1) return false;
        return correspondeStatus(fotos, modoStatus) && correspondeBusca(grupoId, fotos, termo);
      });

      container.innerHTML = '';
      cursor = 0;
      renderizarProximoLote();
    }

    btnMais.addEventListener('click', renderizarProximoLote);
    chkIndividuais.addEventListener('change', aplicarFiltros);
    campoBusca.addEventListener('input', aplicarFiltros);
    if (filtroStatus) filtroStatus.addEventListener('change', aplicarFiltros);

    if ('IntersectionObserver' in window) {
      const observador = new IntersectionObserver((entradas) => {
        if (entradas[0].isIntersecting && cursor < gruposFiltrados.length) renderizarProximoLote();
      }, { rootMargin: '400px' });
      observador.observe(btnMais);
    }

    aplicarFiltros();
"""


class ExportadorResultado:
    """Etapa 4: Avalia clusters contra o gabarito opcional e exporta o relatório HTML paginado."""

    def __init__(
        self,
        arquivo_clusters: Path = ARQUIVO_CLUSTERS,
        arquivo_html: Path = ARQUIVO_HTML_RESULTADO,
        caminho_gabarito: Path | None = ARQUIVO_GABARITO,
        abrir_navegador: bool = True,
    ) -> None:
        self.arquivo_clusters = arquivo_clusters
        self.arquivo_html = arquivo_html
        self.caminho_gabarito = caminho_gabarito
        self.abrir_navegador = abrir_navegador

    @staticmethod
    def _extrair_par_gabarito(linha: str) -> tuple[str, str] | None:
        partes = linha.strip().split()
        if len(partes) < 2:
            return None
        return os.path.basename(partes[0]), partes[1]

    @staticmethod
    def _caminho_valido(caminho: Path | None) -> bool:
        return caminho is not None and caminho.is_file()

    def carregar_gabarito(self) -> dict[str, str]:
        if not self._caminho_valido(self.caminho_gabarito):
            return {}

        mapa: dict[str, str] = {}
        for linha in self.caminho_gabarito.read_text(encoding="utf-8").splitlines():
            par = self._extrair_par_gabarito(linha)
            if par is not None:
                mapa[par[0]] = par[1]
        return mapa

    @staticmethod
    def _registrar_grupo_nas_observacoes(
        gid: int,
        imagens: list[str],
        gabarito: dict[str, str],
        obs: ObservacoesGabarito,
    ) -> None:
        eh_multi = len(imagens) >= 2
        for caminho_str in imagens:
            ident = gabarito.get(os.path.basename(caminho_str))
            if ident is None:
                continue
            obs.contagem_global[ident] = obs.contagem_global.get(ident, 0) + 1
            obs.grupos_todos.append(gid)
            obs.ids_todos.append(ident)
            if eh_multi:
                obs.grupos_multi.append(gid)
                obs.ids_multi.append(ident)

    @classmethod
    def _coletar_observacoes_gabarito(
        cls,
        grupos: list[dict],
        gabarito: dict[str, str],
    ) -> ObservacoesGabarito:
        obs = ObservacoesGabarito()
        for item in grupos:
            cls._registrar_grupo_nas_observacoes(int(item["grupo"]), item.get("imagens", []), gabarito, obs)
        return obs

    @staticmethod
    def calcular_precisao_recall(grupos_obs: list[int], ids_obs: list[str]) -> tuple[float, float, float]:
        if len(grupos_obs) < 2:
            return 0.0, 0.0, 0.0
        _, fp, fn, tp = pair_confusion_matrix(ids_obs, grupos_obs).ravel()
        precisao = float(tp) / max(1.0, float(tp + fp))
        recall = float(tp) / max(1.0, float(tp + fn))
        f1 = 2.0 * precisao * recall / max(1e-12, precisao + recall)
        return precisao, recall, f1

    @staticmethod
    def _resolver_pareamento_principal(
        grupos_unicos: np.ndarray,
        ids_unicos: np.ndarray,
        candidatos: csr_matrix,
    ) -> tuple[dict[int, str], dict[str, int]]:
        if candidatos.nnz == 0:
            return {}, {}

        m, k_ids = candidatos.shape
        custo = hstack([-candidatos.astype(np.float64), -1e-9 * eye(m, format="csr")], format="csr")
        lin_ind, col_ind = min_weight_full_bipartite_matching(custo)

        id_por_grupo: dict[int, str] = {}
        cluster_por_id: dict[str, int] = {}
        for r, c in zip(lin_ind.tolist(), col_ind.tolist()):
            if c < k_ids:
                gid = int(grupos_unicos[r])
                ident = str(ids_unicos[c])
                id_por_grupo[gid] = ident
                cluster_por_id[ident] = gid
        return id_por_grupo, cluster_por_id

    @staticmethod
    def _identificar_fragmentos_locais(
        grupos_unicos: np.ndarray,
        ids_unicos: np.ndarray,
        candidatos: csr_matrix,
        id_principal_por_grupo: dict[int, str],
    ) -> dict[int, str]:
        fragmentos: dict[int, str] = {}
        indptr, indices, dados = candidatos.indptr, candidatos.indices, candidatos.data
        for r, gid_raw in enumerate(grupos_unicos.tolist()):
            ini, fim = int(indptr[r]), int(indptr[r + 1])
            if gid_raw not in id_principal_por_grupo and ini < fim:
                melhor_pos = int(np.argmax(dados[ini:fim]))
                fragmentos[int(gid_raw)] = str(ids_unicos[indices[ini + melhor_pos]])
        return fragmentos

    @classmethod
    def _encaixar_clusters_multiplos(
        cls,
        grupos_multi: list[int],
        ids_multi: list[str],
    ) -> tuple[dict[int, str], dict[str, int], dict[int, str]]:
        if not grupos_multi:
            return {}, {}, {}

        grupos_unicos, g_inv = np.unique(np.asarray(grupos_multi, dtype=np.int32), return_inverse=True)
        ids_unicos, id_inv = np.unique(np.asarray(ids_multi, dtype=object), return_inverse=True)

        cont = contingency_matrix(g_inv, id_inv, sparse=True).tocsr()
        candidatos = cont.multiply(cont >= 2).tocsr()
        candidatos.eliminate_zeros()

        id_princ, cluster_princ = cls._resolver_pareamento_principal(grupos_unicos, ids_unicos, candidatos)
        id_frag = cls._identificar_fragmentos_locais(grupos_unicos, ids_unicos, candidatos, id_princ)
        return id_princ, cluster_princ, id_frag

    @staticmethod
    def _classificar_grupo_individual(
        imagem: str,
        gabarito: dict[str, str],
        contagem_global: dict[str, int],
        cluster_por_id: dict[str, int],
    ) -> tuple[int, str, int, list[tuple[int, str]]]:
        ident = gabarito.get(os.path.basename(imagem))
        if ident is None:
            return STATUS_SEM_GABARITO, "", -1, [(STATUS_SEM_GABARITO, "")]
        if contagem_global[ident] == 1:
            return STATUS_CORRETA, ident, -1, [(STATUS_CORRETA, ident)]
        return STATUS_ERRADA, ident, cluster_por_id.get(ident, -1), [(STATUS_ERRADA, ident)]

    @staticmethod
    def _determinar_alvo_cluster_multiplo(
        gid: int,
        id_principal: dict[int, str],
        id_fragmento: dict[int, str],
        cluster_por_id: dict[str, int],
    ) -> tuple[int, str, int]:
        if gid in id_principal:
            return STATUS_CORRETA, id_principal[gid], gid
        if gid in id_fragmento:
            alvo = id_fragmento[gid]
            return STATUS_FRAGMENTADA, alvo, cluster_por_id.get(alvo, -1)
        return STATUS_ERRADA, "", -1

    @staticmethod
    def _status_foto_em_multiplo(ident: str | None, tipo_cluster: int, id_alvo: str) -> tuple[int, str]:
        if ident is None:
            return STATUS_SEM_GABARITO, ""
        if ident != id_alvo:
            return STATUS_ERRADA, ident
        return tipo_cluster, ident

    @classmethod
    def _classificar_grupo_multiplo(
        cls,
        gid: int,
        imagens: list[str],
        gabarito: dict[str, str],
        id_principal: dict[int, str],
        id_fragmento: dict[int, str],
        cluster_por_id: dict[str, int],
    ) -> tuple[int, str, int, list[tuple[int, str]]]:
        tipo_c, id_alvo, ref_princ = cls._determinar_alvo_cluster_multiplo(
            gid, id_principal, id_fragmento, cluster_por_id
        )
        fotos_status = [
            cls._status_foto_em_multiplo(gabarito.get(os.path.basename(cam)), tipo_c, id_alvo)
            for cam in imagens
        ]
        return tipo_c, id_alvo, ref_princ, fotos_status

    @classmethod
    def _avaliar_um_grupo(
        cls,
        item: dict,
        gabarito: dict[str, str],
        contagem_global: dict[str, int],
        id_principal: dict[int, str],
        id_fragmento: dict[int, str],
        cluster_por_id: dict[str, int],
    ) -> tuple[int, str, int, list[tuple[int, str]]]:
        gid = int(item["grupo"])
        imagens = item.get("imagens", [])
        if len(imagens) == 1:
            return cls._classificar_grupo_individual(imagens[0], gabarito, contagem_global, cluster_por_id)
        return cls._classificar_grupo_multiplo(gid, imagens, gabarito, id_principal, id_fragmento, cluster_por_id)

    @classmethod
    def avaliar_clusters_com_gabarito(cls, grupos: list[dict], gabarito: dict[str, str]) -> dict:
        if not gabarito:
            return {"tem_gabarito": False}

        obs = cls._coletar_observacoes_gabarito(grupos, gabarito)
        if not obs.contagem_global:
            return {"tem_gabarito": False}

        precisao, recall, f1 = cls.calcular_precisao_recall(obs.grupos_todos, obs.ids_todos)
        id_princ, cluster_por_id, id_frag = cls._encaixar_clusters_multiplos(obs.grupos_multi, obs.ids_multi)

        contadores = {STATUS_CORRETA: 0, STATUS_FRAGMENTADA: 0, STATUS_ERRADA: 0, STATUS_SEM_GABARITO: 0}
        avaliacao_grupos = {}
        for item in grupos:
            res = cls._avaliar_um_grupo(item, gabarito, obs.contagem_global, id_princ, id_frag, cluster_por_id)
            avaliacao_grupos[int(item["grupo"])] = res
            for st, _ in res[3]:
                contadores[st] += 1

        return {
            "tem_gabarito": True,
            "verdes": contadores[STATUS_CORRETA],
            "amarelas": contadores[STATUS_FRAGMENTADA],
            "vermelhas": contadores[STATUS_ERRADA],
            "sem_gabarito": contadores[STATUS_SEM_GABARITO],
            "precisao": precisao,
            "recall": recall,
            "f1": f1,
            "cluster_principal_por_id": cluster_por_id,
            "grupos": avaliacao_grupos,
        }

    @staticmethod
    def _obter_indice_pasta_uri(
        pasta_str: str,
        cache_uri: dict[str, int],
        lista_pastas: list[str],
    ) -> int:
        existente = cache_uri.get(pasta_str)
        if existente is not None:
            return existente

        caminho_pasta = Path(pasta_str) if pasta_str else PASTA_PROJETO
        if not caminho_pasta.is_absolute():
            caminho_pasta = PASTA_PROJETO / caminho_pasta
        uri_pasta = caminho_pasta.resolve().as_uri().rstrip("/") + "/"

        novo_idx = len(lista_pastas)
        cache_uri[pasta_str] = novo_idx
        lista_pastas.append(uri_pasta)
        return novo_idx

    @classmethod
    def _compactar_fotos_grupo(
        cls,
        imagens: list[str],
        lista_status: list[tuple[int, str]],
        cache_uri: dict[str, int],
        lista_pastas: list[str],
    ) -> list[list]:
        fotos = []
        for pos, caminho_str in enumerate(imagens):
            pasta_str, nome_arquivo = os.path.split(caminho_str)
            idx_pasta = cls._obter_indice_pasta_uri(pasta_str, cache_uri, lista_pastas)
            st_foto, id_foto = lista_status[pos]
            fotos.append([idx_pasta, nome_arquivo, st_foto, id_foto])
        return fotos

    @classmethod
    def _compactar_dados_para_html(cls, dados_clusters: dict, gabarito: dict[str, str] | None = None) -> dict:
        grupos_entrada = dados_clusters.get("grupos", [])
        avaliacao = cls.avaliar_clusters_com_gabarito(grupos_entrada, gabarito or {})
        mapa_aval = avaliacao.get("grupos", {})

        cache_uri: dict[str, int] = {}
        lista_pastas: list[str] = []
        grupos_compactos = []

        for item in grupos_entrada:
            gid = int(item["grupo"])
            imagens = item.get("imagens", [])
            padrao = (STATUS_SEM_GABARITO, "", -1, [(STATUS_SEM_GABARITO, "")] * len(imagens))
            tipo_c, id_ref, ref_princ, lista_st = mapa_aval.get(gid, padrao)
            fotos = cls._compactar_fotos_grupo(imagens, lista_st, cache_uri, lista_pastas)
            grupos_compactos.append([gid, fotos, tipo_c, id_ref, ref_princ])

        grupos_multiplos = int(dados_clusters.get("grupos_multiplos", dados_clusters.get("grupos_hdbscan", 0)))
        return {
            "total_faces": int(dados_clusters.get("total_faces", 0)),
            "total_grupos": int(dados_clusters.get("total_grupos", 0)),
            "grupos_multiplos": grupos_multiplos,
            "grupos_individuais": int(dados_clusters.get("grupos_individuais", 0)),
            "tem_gabarito": bool(avaliacao.get("tem_gabarito", False)),
            "verdes": int(avaliacao.get("verdes", 0)),
            "amarelas": int(avaliacao.get("amarelas", 0)),
            "vermelhas": int(avaliacao.get("vermelhas", 0)),
            "sem_gabarito": int(avaliacao.get("sem_gabarito", 0)),
            "precisao": float(avaliacao.get("precisao", 0.0)),
            "recall": float(avaliacao.get("recall", 0.0)),
            "f1": float(avaliacao.get("f1", 0.0)),
            "pastas": lista_pastas,
            "grupos": grupos_compactos,
        }

    @staticmethod
    def _montar_blocos_gabarito_html(payload: dict) -> tuple[str, str]:
        if not payload["tem_gabarito"]:
            return "", ""

        avaliadas = max(1, payload["verdes"] + payload["amarelas"] + payload["vermelhas"])
        p_verde = payload["verdes"] / avaliadas * 100
        p_amarela = payload["amarelas"] / avaliadas * 100
        p_vermelha = payload["vermelhas"] / avaliadas * 100
        prec = payload["precisao"] * 100
        rec = payload["recall"] * 100
        f1 = payload["f1"] * 100

        resumo_html = (
            f'<p class="resumo-gabarito">'
            f'<span class="tag-resumo metrica" title="Pairwise Precision: proporção de pares agrupados que são da mesma pessoa">Precision: {prec:.2f}%</span>'
            f'<span class="tag-resumo metrica" title="Pairwise Recall: proporção de pares da mesma pessoa reunidos no mesmo cluster">Recall: {rec:.2f}%</span>'
            f'<span class="tag-resumo metrica" title="Média harmônica entre Precision e Recall">F1: {f1:.2f}%</span>'
            f'<span class="tag-resumo verde">Corretas: {payload["verdes"]} ({p_verde:.2f}%)</span>'
            f'<span class="tag-resumo amarela">Fragmentos: {payload["amarelas"]} ({p_amarela:.2f}%)</span>'
            f'<span class="tag-resumo vermelha">Erradas: {payload["vermelhas"]} ({p_vermelha:.2f}%)</span>'
            f"</p>"
        )
        filtro_html = (
            '<select id="filtro-status">'
            '<option value="todos">Todos os clusters</option>'
            '<option value="erros">Com erros (borda vermelha)</option>'
            '<option value="fragmentos">Fragmentados (borda amarela)</option>'
            '<option value="corretos">100% corretos (borda verde)</option>'
            "</select>"
        )
        return resumo_html, filtro_html

    @classmethod
    def gerar_html_clusters(cls, dados_clusters: dict, gabarito: dict[str, str] | None = None) -> str:
        payload = cls._compactar_dados_para_html(dados_clusters, gabarito)
        json_seguro = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        bloco_metricas, bloco_filtro = cls._montar_blocos_gabarito_html(payload)

        return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8">
  <title>Resultado da Clusterização Facial</title>
  <style>{ESTILOS_CSS}</style>
</head>
<body>
  <header>
    <div>
      <h1>Resultado da Clusterização de Faces</h1>
      <p>
        Total de faces: <strong>{payload["total_faces"]}</strong> |
        Total de clusters: <strong>{payload["total_grupos"]}</strong>
        (Clusters com 2+ fotos: <strong>{payload["grupos_multiplos"]}</strong> |
        Individuais: {payload["grupos_individuais"]})
      </p>
      {bloco_metricas}
    </div>
    <div class="controles">
      <input type="search" id="campo-busca" placeholder="Buscar cluster, arquivo ou id:2880...">
      {bloco_filtro}
      <label>
        <input type="checkbox" id="chk-individuais">
        Ocultar grupos individuais (1 foto)
      </label>
    </div>
  </header>

  <main id="lista-clusters"></main>
  <div id="rodape-paginacao">
    <button id="btn-carregar-mais" class="btn-acao" style="display:none">Carregar mais clusters</button>
  </div>

  <script id="dados-clusters" type="application/json">{json_seguro}</script>
  <script>{SCRIPT_JS}</script>
</body>
</html>
"""

    @staticmethod
    def _salvar_texto_atomico(conteudo: str, destino: Path) -> None:
        caminho_temp = destino.with_suffix(".html.tmp")
        caminho_temp.write_text(conteudo, encoding="utf-8")
        caminho_temp.replace(destino)

    def executar(self) -> bool:
        print("\n=== Etapa 4: Visualização de Resultados ===")
        if not self.arquivo_clusters.is_file():
            print(f"Arquivo de clusters não encontrado: {self.arquivo_clusters}")
            print("Execute primeiro a Etapa 3 (STEP=3).")
            return False

        dados_clusters = json.loads(self.arquivo_clusters.read_text(encoding="utf-8"))
        gabarito = self.carregar_gabarito()
        if gabarito:
            print(f"Gabarito carregado ({len(gabarito)} registros): {self.caminho_gabarito}")

        self.arquivo_html.parent.mkdir(parents=True, exist_ok=True)
        self._salvar_texto_atomico(self.gerar_html_clusters(dados_clusters, gabarito), self.arquivo_html)

        tamanho_mb = self.arquivo_html.stat().st_size / (1024 * 1024)
        print(f"Relatório HTML gerado ({tamanho_mb:.2f} MB): {self.arquivo_html}")
        if self.abrir_navegador:
            webbrowser.open(self.arquivo_html.resolve().as_uri())
        return True
