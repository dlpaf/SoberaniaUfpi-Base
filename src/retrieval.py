"""
Retrieval HÍBRIDO: busca vetorial (ChromaDB) + busca lexical (BM25), com fusão
dos dois rankings por RRF (Reciprocal Rank Fusion).

Por que híbrido? A busca vetorial captura semelhança semântica, mas falha com
termos raros e exatos do domínio normativo (ex.: "stricto sensu", "CEPEX",
números de artigo) — exatamente onde a BM25 é imbatível. A fusão RRF combina os
dois rankings por POSIÇÃO (score = soma de 1/(60+posição) em cada lista), sem
precisar calibrar escalas de score diferentes.
"""

import re
import unicodedata

import chromadb
from rank_bm25 import BM25Okapi

from src import config
from src.embeddings import get_embedder

log = config.get_logger("retrieval")

# Caches por processo: coleção aberta e índice BM25 (barato de montar, mas não
# precisa refazer a cada pergunta).
_colecao_cache = None
_bm25_cache = None  # (num_chunks, bm25, ids, textos, metadatas)


def get_collection(create=False, reset=False):
    """
    Abre (ou cria) a coleção do ChromaDB persistida em data/chroma_db/.

    - create=False: apenas abre uma coleção existente (uso em busca).
    - create=True : cria a coleção se não existir (uso na ingestão).
    - reset=True  : apaga e recria a coleção do zero (evita duplicatas).

    Nota: a coleção NÃO tem embedding_function registrada — os vetores são
    calculados explicitamente (src/embeddings.py) na ingestão e na busca, o que
    permite os prefixos "passage:"/"query:" exigidos pelos modelos e5. Por isso,
    sempre consulte com query_embeddings (nunca query_texts).
    """
    global _colecao_cache, _bm25_cache

    # Caminho de leitura simples: reutiliza a coleção já aberta, se houver.
    if not create and not reset and _colecao_cache is not None:
        return _colecao_cache

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))

    if reset:
        try:
            client.delete_collection(name=config.COLLECTION_NAME)
            _bm25_cache = None
            _colecao_cache = None
            log.info("Coleção '%s' apagada para reindexação.", config.COLLECTION_NAME)
        except Exception:
            pass  # coleção ainda não existia

    if create:
        # "cosine" costuma funcionar bem com embeddings de sentence-transformers.
        return client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    colecao = client.get_collection(name=config.COLLECTION_NAME)
    _colecao_cache = colecao
    return colecao


# ---------------------------------------------------------------------------
# Índice lexical (BM25)
# ---------------------------------------------------------------------------
def _tokenizar(texto):
    """Minúsculas, sem acentos, só palavras — deixa a BM25 robusta a grafias."""
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(ch for ch in texto if not unicodedata.combining(ch))
    return re.findall(r"\w+", texto.lower())


def _get_bm25(colecao):
    """Monta (e cacheia) o índice BM25 sobre todos os chunks da coleção."""
    global _bm25_cache

    total = colecao.count()
    if _bm25_cache is not None and _bm25_cache[0] == total:
        return _bm25_cache[1:]

    log.info("Montando índice BM25 sobre %d chunks...", total)
    dados = colecao.get(include=["documents", "metadatas"])
    ids, textos, metas = dados["ids"], dados["documents"], dados["metadatas"]
    bm25 = BM25Okapi([_tokenizar(t) for t in textos])

    _bm25_cache = (total, bm25, ids, textos, metas)
    return bm25, ids, textos, metas


# ---------------------------------------------------------------------------
# Busca híbrida
# ---------------------------------------------------------------------------
def buscar(pergunta, k=None, debug=False):
    """
    Busca os top-k chunks mais relevantes combinando busca vetorial e BM25.

    Retorna uma lista de dicionários com: texto, metadata e score (score RRF da
    fusão — serve para ordenar/comparar dentro da mesma pergunta; valores
    típicos ficam entre ~0.016 e ~0.033).
    """
    k = k or config.TOP_K

    try:
        colecao = get_collection(create=False)
    except Exception as exc:
        raise RuntimeError(
            "Não foi possível abrir a coleção. Você já rodou a ingestão "
            "(python -m src.main --ingerir)?"
        ) from exc

    bm25, ids, textos, metas = _get_bm25(colecao)
    por_id = {i: (t, m) for i, t, m in zip(ids, textos, metas)}

    # Cada ranking contribui com mais candidatos do que o k final: a fusão
    # decide quem fica.
    n = min(max(4 * k, 20), len(ids))

    # ---- ranking 1: vetorial (semântico) ----
    emb = get_embedder().embed_query(pergunta)
    res = colecao.query(query_embeddings=[emb], n_results=n, include=["distances"])
    rank_vetorial = res["ids"][0]

    # ---- ranking 2: lexical (BM25) ----
    scores_bm25 = bm25.get_scores(_tokenizar(pergunta))
    ordem = sorted(range(len(ids)), key=lambda i: scores_bm25[i], reverse=True)[:n]
    # score 0 = nenhum termo em comum; não deve entrar no ranking.
    rank_lexical = [ids[i] for i in ordem if scores_bm25[i] > 0]

    # ---- fusão RRF: score = soma de 1/(60 + posição) em cada ranking ----
    RRF_K = 60
    fundido = {}
    for ranking in (rank_vetorial, rank_lexical):
        for pos, cid in enumerate(ranking):
            fundido[cid] = fundido.get(cid, 0.0) + 1.0 / (RRF_K + pos + 1)

    melhores = sorted(fundido.items(), key=lambda kv: kv[1], reverse=True)[:k]

    chunks = []
    for cid, score in melhores:
        texto, meta = por_id[cid]
        chunks.append({"texto": texto, "metadata": meta, "score": round(score, 4)})

    if debug:
        _imprimir_chunks(pergunta, chunks)

    return chunks


def _imprimir_chunks(pergunta, chunks):
    """Mostra no terminal os chunks recuperados (modo debug/teste)."""
    print("\n" + "=" * 78)
    print(f"[RETRIEVAL] Pergunta: {pergunta}")
    print(f"[RETRIEVAL] {len(chunks)} chunk(s) recuperado(s) (busca híbrida):")
    print("=" * 78)
    for i, c in enumerate(chunks, start=1):
        doc = c["metadata"].get("documento", "?")
        art = c["metadata"].get("artigo", "?")
        preview = c["texto"].replace("\n", " ")[:220]
        print(f"\n[{i}] score={c['score']:.4f} | doc='{doc}' | artigo={art}")
        print(f"    {preview}...")
    print("=" * 78 + "\n")
