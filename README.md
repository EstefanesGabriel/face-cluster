# Face Cluster

Pipeline modular e escalável organizado em **4 classes coesas** para detecção e alinhamento da face dominante (`DetectorFaces`), geração plugável de embeddings (`GeradorEmbeddings`), clusterização $O(N \log N)$ via Faiss HNSW + Chinese Whispers (`ClusterizadorFaces`) e visualização HTML paginada com **Precision**, **Recall** e avaliação automática por gabarito (`ExportadorResultado`).

## 1. Execução Rápida

Com Python instalado, execute no PowerShell ou Prompt de Comando:

```powershell
.\run.ps1
```
*(Ou dê dois cliques / execute `run.bat`)*

---

## 2. Configurando as Etapas Numéricas (`0` a `4`) no `.env`

Edite o arquivo `.env` na raiz do projeto:

```ini
INPUT_DIR=C:\Dev\celeba\input-clustering

# Etapa: 0 = todas | 1 = detectar | 2 = embedding | 3 = clusterizar | 4 = resultado
STEP=0

MAX_IMAGES=0
SIMILARITY_THRESHOLD=0.52
EMBEDDING_MODEL=sface
GROUND_TRUTH_FILE=./identity_CelebA.txt
```

Você também pode informar o número da etapa diretamente via linha de comando:

```powershell
.\.venv\Scripts\python.exe main.py 0   # Executa todas as 4 etapas
.\.venv\Scripts\python.exe main.py 1   # DetectorFaces (faces.json + rostos_alinhados.npy)
.\.venv\Scripts\python.exe main.py 2   # GeradorEmbeddings (embeddings.npy)
.\.venv\Scripts\python.exe main.py 3   # ClusterizadorFaces (clusters.json)
.\.venv\Scripts\python.exe main.py 4   # ExportadorResultado (resultado.html)
```

---

## 3. Como Plugar Outro Modelo de Embedding

A classe `GeradorEmbeddings` ([embeddings.py](embeddings.py)) descobre automaticamente a dimensão $D$ do vetor (ex.: `128D`, `256D`, `512D`) a partir do primeiro rosto alinhado (`112x112` BGR). Para adicionar um novo modelo sem precisar rodar a Etapa 1 novamente:

1. Crie uma classe com `nome` e `extrair(self, rosto_bgr: np.ndarray) -> np.ndarray` em `embeddings.py`:
   ```python
   class MeuModeloCustomizado:
       nome = "meu_modelo"

       def extrair(self, rosto_bgr: np.ndarray) -> np.ndarray:
           ...  # retorna vetor 1D float32 de qualquer dimensão
   ```
2. Registre-a em `MODELOS_DISPONIVEIS` (`"meu_modelo": MeuModeloCustomizado`) e ajuste `EMBEDDING_MODEL=meu_modelo` no `.env`.

---

## 4. Métricas e Avaliação Visual com Gabarito (`resultado.html`)

Quando `GROUND_TRUTH_FILE` aponta para um arquivo válido (como `identity_CelebA.txt`), `ExportadorResultado` calcula **Precision**, **Recall** e **F1** e realiza o encaixe global 1-para-1 colorindo cada foto:

- **Borda Verde (Correta)**: foto pertencente à identidade encaixada no cluster principal, ou grupo individual cuja identidade só possui 1 foto na execução.
- **Borda Amarela (Fragmento)**: cluster menor com $\ge 2$ fotos da mesma pessoa separado do cluster principal.
- **Borda Vermelha (Errada)**: foto intrusa dentro de um cluster, grupo sem repetição de identidade, ou foto isolada quando havia outras fotos da mesma pessoa na execução.
