"""
Configurações centrais do projeto SoberanIA UFPI.

Todas as chaves sensíveis e parâmetros ajustáveis são lidos de variáveis de
ambiente (arquivo .env). Aqui definimos também os valores padrão de forma que o
projeto rode "out of the box" para estudo, precisando apenas das chaves de API.
"""

import os
import logging
from pathlib import Path

from dotenv import load_dotenv

# Carrega o arquivo .env que fica na raiz do projeto (um nível acima de src/).
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# ---------------------------------------------------------------------------
# Caminhos de dados
# ---------------------------------------------------------------------------
DOCUMENTOS_DIR = BASE_DIR / "data" / "documentos"   # onde ficam os PDFs de entrada
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"         # base vetorial persistida

# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
# "local"  -> usa sentence-transformers na sua máquina (padrão, sem custo e sem
#             enviar os documentos institucionais para fora).
# "openai" -> usa a API da OpenAI (apenas para comparação futura; exige chave).
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "local").lower()
# e5-large: retrieval multilíngue muito superior ao antigo paraphrase-mpnet
# (exige os prefixos "query:"/"passage:", aplicados em src/embeddings.py).
EMBEDDING_MODEL_LOCAL = os.getenv(
    "EMBEDDING_MODEL_LOCAL", "intfloat/multilingual-e5-large"
)
EMBEDDING_MODEL_OPENAI = os.getenv("EMBEDDING_MODEL_OPENAI", "text-embedding-3-small")

# ---------------------------------------------------------------------------
# Chunking (divisão dos documentos em pedaços)
# ---------------------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))       # tamanho alvo em caracteres
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))  # sobreposição entre chunks

# ---------------------------------------------------------------------------
# Retrieval (busca)
# ---------------------------------------------------------------------------
# 8 chunks: com a busca híbrida, a resposta certa às vezes chega nas posições
# 6-8; o custo extra de contexto é irrisório perto do ganho de recall.
TOP_K = int(os.getenv("TOP_K", "8"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "resolucoes_ufpi")

# ---------------------------------------------------------------------------
# OpenRouter (gateway de LLMs compatível com a API da OpenAI)
# ---------------------------------------------------------------------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

# Modelo padrão para geração. Pode ser trocado pelo parâmetro --modelo na CLI.
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "meta-llama/llama-3.3-70b-instruct")
# Modelo gratuito para testes sem custo (sufixo :free no OpenRouter).
FREE_MODEL = os.getenv("FREE_MODEL", "meta-llama/llama-3.3-70b-instruct:free")

# Cabeçalhos opcionais recomendados pelo OpenRouter (aparecem no ranking deles).
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "https://github.com/")
OPENROUTER_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "SoberanIA-UFPI")

# Quantas vezes tentar de novo em caso de erro (0 = falha imediata). Mantido
# baixo por causa dos modelos :free, que retornam 429 com espera longa.
OPENROUTER_MAX_RETRIES = int(os.getenv("OPENROUTER_MAX_RETRIES", "0"))

# ---------------------------------------------------------------------------
# OpenAI (usado apenas se EMBEDDING_BACKEND=openai)
# ---------------------------------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ---------------------------------------------------------------------------
# Langfuse (observabilidade / tracing)
# ---------------------------------------------------------------------------
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
# Aceita tanto LANGFUSE_BASE_URL (nome pedido no projeto) quanto LANGFUSE_HOST.
LANGFUSE_HOST = os.getenv("LANGFUSE_BASE_URL") or os.getenv(
    "LANGFUSE_HOST", "https://cloud.langfuse.com"
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


def get_logger(nome: str) -> logging.Logger:
    """Retorna um logger já configurado para o módulo informado."""
    return logging.getLogger(nome)
