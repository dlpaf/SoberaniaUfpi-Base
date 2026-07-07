"""
Retrieval: acesso à base vetorial (ChromaDB) e busca dos chunks mais relevantes.
"""

import chromadb

from src import config
from src.embeddings import get_embedding_function

log = config.get_logger("retrieval")

# Cache da coleção de leitura: evita recarregar o modelo de embeddings a cada
# pergunta (importante no modo chat, que faz várias buscas seguidas).
_colecao_cache = None


def get_collection(create=False, reset=False):
    """
    Abre (ou cria) a coleção do ChromaDB persistida em data/chroma_db/.

    - create=False: apenas abre uma coleção existente (uso em busca).
    - create=True : cria a coleção se não existir (uso na ingestão).
    - reset=True  : apaga e recria a coleção do zero (evita duplicatas).
    """
    global _colecao_cache
    # Caminho de leitura simples: reutiliza a coleção já aberta, se houver.
    if not create and not reset and _colecao_cache is not None:
        return _colecao_cache

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    ef = get_embedding_function()

    if reset:
        try:
            client.delete_collection(name=config.COLLECTION_NAME)
            log.info("Coleção '%s' apagada para reindexação.", config.COLLECTION_NAME)
        except Exception:
            pass  # coleção ainda não existia

    if create:
        # "cosine" costuma funcionar bem com embeddings de sentence-transformers.
        return client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )

    colecao = client.get_collection(name=config.COLLECTION_NAME, embedding_function=ef)
    _colecao_cache = colecao
    return colecao


def buscar(pergunta, k=None, debug=False):
    """
    Busca os top-k chunks mais relevantes para a pergunta.

    Retorna uma lista de dicionários com: texto, metadata, distancia e score
    (similaridade aproximada = 1 - distancia, já que usamos distância de cosseno).
    """
    k = k or config.TOP_K

    try:
        colecao = get_collection(create=False)
    except Exception as exc:
        raise RuntimeError(
            "Não foi possível abrir a coleção. Você já rodou a ingestão "
            "(python -m src.main --ingerir)?"
        ) from exc

    resultado = colecao.query(
        query_texts=[pergunta],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    documentos = resultado["documents"][0]
    metadados = resultado["metadatas"][0]
    distancias = resultado["distances"][0]

    chunks = []
    for texto, meta, dist in zip(documentos, metadados, distancias):
        chunks.append(
            {
                "texto": texto,
                "metadata": meta,
                "distancia": dist,
                "score": round(1 - dist, 4),  # similaridade aproximada
            }
        )

    if debug:
        _imprimir_chunks(pergunta, chunks)

    return chunks


def _imprimir_chunks(pergunta, chunks):
    """Mostra no terminal os chunks recuperados (modo debug/teste)."""
    print("\n" + "=" * 78)
    print(f"[RETRIEVAL] Pergunta: {pergunta}")
    print(f"[RETRIEVAL] {len(chunks)} chunk(s) recuperado(s):")
    print("=" * 78)
    for i, c in enumerate(chunks, start=1):
        doc = c["metadata"].get("documento", "?")
        art = c["metadata"].get("artigo", "?")
        preview = c["texto"].replace("\n", " ")[:220]
        print(f"\n[{i}] score={c['score']:.4f} | doc='{doc}' | artigo={art}")
        print(f"    {preview}...")
    print("=" * 78 + "\n")
