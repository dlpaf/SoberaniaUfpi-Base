"""
SoberanIA UFPI — protótipo de estudo de RAG sobre resoluções institucionais.

Pacote com o pipeline completo:
  - config.py         -> configurações e variáveis de ambiente
  - embeddings.py     -> função de embeddings (local ou via API)
  - ingest.py         -> leitura dos PDFs, chunking e indexação no ChromaDB
  - retrieval.py      -> busca dos trechos mais relevantes
  - generation.py     -> chamada ao modelo via OpenRouter
  - observability.py  -> instrumentação com Langfuse
  - main.py           -> interface de linha de comando (CLI)
"""
