"""
Função de embeddings compartilhada entre ingestão e busca.

Usamos a abstração de "embedding function" do próprio ChromaDB: assim, ao criar
a coleção com uma dessas funções, o Chroma calcula os vetores automaticamente
tanto na hora de indexar (add) quanto na hora de perguntar (query), garantindo
que os dois lados usem exatamente o mesmo modelo.
"""

from src import config

log = config.get_logger("embeddings")


def get_embedding_function():
    """
    Devolve a função de embeddings de acordo com EMBEDDING_BACKEND.

    - "local" (padrão): sentence-transformers, modelo multilíngue rodando na sua
      máquina. Sem custo e sem enviar os documentos para fora.
    - "openai": usa a API da OpenAI (apenas para comparação; exige OPENAI_API_KEY).
    """
    # Import tardio: só carrega as dependências pesadas quando realmente usadas.
    from chromadb.utils import embedding_functions

    if config.EMBEDDING_BACKEND == "openai":
        if not config.OPENAI_API_KEY:
            raise RuntimeError(
                "EMBEDDING_BACKEND=openai exige a variável OPENAI_API_KEY no .env"
            )
        log.info("Embeddings via API OpenAI: %s", config.EMBEDDING_MODEL_OPENAI)
        return embedding_functions.OpenAIEmbeddingFunction(
            api_key=config.OPENAI_API_KEY,
            model_name=config.EMBEDDING_MODEL_OPENAI,
        )

    # Backend padrão: local com sentence-transformers.
    log.info("Embeddings locais (sentence-transformers): %s", config.EMBEDDING_MODEL_LOCAL)
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=config.EMBEDDING_MODEL_LOCAL
    )
