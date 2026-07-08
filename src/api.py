"""
API HTTP do SoberanIA UFPI — expõe o pipeline de RAG para o frontend de testes.

Reutiliza a função `responder()` de src/main.py, então toda a instrumentação do
Langfuse (trace por pergunta, spans de retrieval e generation) continua
funcionando exatamente como no CLI.

Como rodar (a partir da raiz do projeto, com o venv ativo):

    uvicorn src.api:app --reload --port 8000

Endpoints:
    GET  /info   -> modelo padrão em uso e catálogo de apelidos (p/ o frontend)
    POST /chat   -> executa o RAG e devolve resposta + modelo + métricas
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src import config, models, retrieval
from src.main import responder
from src.meu_modelo import MODELO as MODELO_ESCOLHIDO

log = config.get_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # "Aquece" a base vetorial na subida do servidor (carrega o modelo de
    # embeddings agora, e não na primeira pergunta do usuário).
    try:
        retrieval.get_collection(create=False)
        log.info("Base vetorial aberta com sucesso.")
    except Exception as exc:
        # Não derruba o servidor: o erro aparece de novo, amigável, no /chat.
        log.warning("Base vetorial indisponível: %s (rode --ingerir)", exc)
    yield


app = FastAPI(
    title="SoberanIA UFPI — API",
    description="API de testes do RAG sobre resoluções da UFPI (OpenRouter + Langfuse).",
    lifespan=lifespan,
)

# CORS liberado: o frontend roda em outra porta (servidor estático local).
# Sem problema aqui porque é uma ferramenta interna de testes, sem autenticação.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas (request/response)
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    pergunta: str = Field(..., min_length=1, description="Pergunta do usuário.")
    # Campo já aceito pela API para a FUTURA seleção de modelo pelo frontend.
    # Enquanto o dropdown estiver desabilitado, ele vem vazio e usamos o modelo
    # definido em src/meu_modelo.py (mesmo comportamento do CLI).
    modelo: str | None = Field(None, description="Apelido ou id OpenRouter (opcional).")
    tipo: str = Field("geral", description="Tipo da pergunta (metadado no Langfuse).")


class Metricas(BaseModel):
    latencia_s: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    custo_usd: float | None = None


class ChatResponse(BaseModel):
    resposta: str
    modelo: str
    metricas: Metricas
    documentos_fonte: list[str]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/info")
def info():
    """Modelo padrão e catálogo — o frontend usa isso no badge e no dropdown."""
    return {
        "modelo_padrao": models.resolver(MODELO_ESCOLHIDO),
        # Catálogo de apelidos (para popular o dropdown de seleção futura).
        "modelos": [
            {"apelido": alias, "id": mid, "descricao": desc}
            for alias, (mid, _cat, desc) in models.MODELOS.items()
        ],
    }


# Endpoint síncrono de propósito: o FastAPI o executa num threadpool, então as
# chamadas bloqueantes (ChromaDB + OpenRouter) não travam o event loop.
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Roda o pipeline RAG completo (retrieval + geração) para uma pergunta."""
    modelo = models.resolver(req.modelo or MODELO_ESCOLHIDO)

    try:
        # Mesma função do CLI: gera 1 trace no Langfuse por requisição.
        chunks, resultados = responder(
            pergunta=req.pergunta.strip(),
            modelos=[modelo],
            tipo=req.tipo,
        )
    except RuntimeError as exc:
        # Ex.: base vetorial inexistente (ingestão não rodada) ou chave ausente.
        raise HTTPException(status_code=503, detail=str(exc))

    r = resultados[0] if resultados else None
    if not r or "erro" in r:
        detalhe = r["erro"] if r else "O modelo não retornou resultado."
        # 502: a falha veio do provedor (ex.: 429 dos modelos :free).
        raise HTTPException(status_code=502, detail=f"Erro ao chamar '{modelo}': {detalhe}")

    return ChatResponse(
        resposta=r["resposta"],
        modelo=r["modelo"],
        metricas=Metricas(
            latencia_s=r["latencia"],
            prompt_tokens=r["prompt_tokens"],
            completion_tokens=r["completion_tokens"],
            total_tokens=r["total_tokens"],
            custo_usd=r["custo"],
        ),
        documentos_fonte=sorted({c["metadata"].get("documento", "?") for c in chunks}),
    )
