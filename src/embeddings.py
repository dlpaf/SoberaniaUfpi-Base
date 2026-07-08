"""
Embeddings compartilhados entre ingestão e busca.

Calculamos os vetores EXPLICITAMENTE (em vez de registrar uma embedding_function
na coleção do Chroma) porque os modelos da família e5 — usados aqui por terem
retrieval multilíngue muito superior — foram treinados com prefixos diferentes
para cada lado: "passage: " no documento indexado e "query: " na consulta.
A embedding_function do Chroma é uma só para os dois lados e não permite isso.
"""

from src import config

log = config.get_logger("embeddings")

# Cache do embedder: o modelo é pesado, carrega uma vez por processo.
_embedder_cache = None


class _EmbedderLocal:
    """sentence-transformers rodando na máquina (sem custo, documentos não saem daqui)."""

    def __init__(self, model_name):
        from sentence_transformers import SentenceTransformer

        log.info("Carregando modelo de embeddings local: %s", model_name)
        self._model = SentenceTransformer(model_name)

        # Prefixos exigidos pela família e5. Para outros modelos, ficam vazios.
        eh_e5 = "e5" in model_name.lower()
        self._prefixo_doc = "passage: " if eh_e5 else ""
        self._prefixo_query = "query: " if eh_e5 else ""

    def embed_documentos(self, textos):
        vetores = self._model.encode(
            [self._prefixo_doc + t for t in textos],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vetores.tolist()

    def embed_query(self, texto):
        vetor = self._model.encode(
            [self._prefixo_query + texto], normalize_embeddings=True
        )
        return vetor[0].tolist()


class _EmbedderOpenAI:
    """Embeddings via API da OpenAI (apenas para comparação; exige OPENAI_API_KEY)."""

    def __init__(self):
        from chromadb.utils import embedding_functions

        log.info("Embeddings via API OpenAI: %s", config.EMBEDDING_MODEL_OPENAI)
        self._ef = embedding_functions.OpenAIEmbeddingFunction(
            api_key=config.OPENAI_API_KEY,
            model_name=config.EMBEDDING_MODEL_OPENAI,
        )

    def embed_documentos(self, textos):
        return self._ef(textos)

    def embed_query(self, texto):
        return self._ef([texto])[0]


def get_embedder():
    """Devolve o embedder configurado (cacheado), conforme EMBEDDING_BACKEND."""
    global _embedder_cache
    if _embedder_cache is None:
        if config.EMBEDDING_BACKEND == "openai":
            if not config.OPENAI_API_KEY:
                raise RuntimeError(
                    "EMBEDDING_BACKEND=openai exige a variável OPENAI_API_KEY no .env"
                )
            _embedder_cache = _EmbedderOpenAI()
        else:
            _embedder_cache = _EmbedderLocal(config.EMBEDDING_MODEL_LOCAL)
    return _embedder_cache
