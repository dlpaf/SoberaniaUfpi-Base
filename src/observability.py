"""
Observabilidade com Langfuse.

Este módulo isola a integração com o Langfuse (SDK Python v4, baseado em
OpenTelemetry). Se as chaves não estiverem configuradas ou o SDK não estiver
instalado, o pipeline continua funcionando normalmente — apenas SEM tracing.
Isso facilita o estudo: dá para rodar o RAG antes mesmo de criar a conta.

Uso típico (ver main.py):

    lf = get_langfuse()
    with trace_attributes(lf, trace_name="rag", tags=[...], metadata={...}):
        with span(lf, name="rag", input=pergunta) as root:
            with span(lf, name="retrieval", input=pergunta) as s:
                ...
                s.update(output=chunks, metadata={"scores": ...})
            with generation(lf, name="generation", model=modelo, input=mensagens) as g:
                ...
                g.update(output=resposta, usage_details={...}, cost_details={...})
            root.update(output=resposta)
    flush(lf)
"""

from contextlib import contextmanager, nullcontext

from src import config

log = config.get_logger("observability")

try:
    from langfuse import Langfuse, propagate_attributes

    _SDK_DISPONIVEL = True
except ImportError:  # SDK ainda não instalado
    _SDK_DISPONIVEL = False


class _SpanDummy:
    """Objeto "no-op": usado quando o Langfuse não está ativo."""

    def update(self, **kwargs):
        return self


def get_langfuse():
    """
    Retorna o cliente Langfuse configurado, ou None se não for possível.

    Retornar None é intencional: o pipeline detecta isso e roda sem tracing.
    """
    if not _SDK_DISPONIVEL:
        log.warning("SDK do Langfuse não instalado — pipeline rodará sem tracing.")
        return None

    if not (config.LANGFUSE_PUBLIC_KEY and config.LANGFUSE_SECRET_KEY):
        log.warning(
            "Chaves do Langfuse ausentes no .env — pipeline rodará sem tracing."
        )
        return None

    return Langfuse(
        public_key=config.LANGFUSE_PUBLIC_KEY,
        secret_key=config.LANGFUSE_SECRET_KEY,
        host=config.LANGFUSE_HOST,
    )


def trace_attributes(client, **atributos):
    """
    Context manager que define atributos de NÍVEL DE TRACE (nome, tags, metadata).

    No SDK v4 isso é feito por propagate_attributes, que precisa envolver a
    criação do span raiz para que os atributos sejam aplicados ao trace inteiro.
    Deve ser aberto o mais cedo possível, ANTES do span raiz.

    Parâmetros aceitos (repassados ao propagate_attributes): trace_name, tags,
    metadata, user_id, session_id, version, environment.
    """
    if client is None:
        return nullcontext()
    # Remove valores None para não sobrescrever nada indevidamente.
    atributos = {k: v for k, v in atributos.items() if v is not None}
    return propagate_attributes(**atributos)


@contextmanager
def span(client, name, **kwargs):
    """Context manager de um span genérico (ex.: retrieval).

    No SDK v4 do Langfuse todos os tipos de observação passam pelo mesmo método
    start_as_current_observation, diferenciados pelo parâmetro as_type.
    """
    if client is None:
        yield _SpanDummy()
        return
    with client.start_as_current_observation(name=name, as_type="span", **kwargs) as s:
        yield s


@contextmanager
def generation(client, name, **kwargs):
    """Context manager de um span de GERAÇÃO (registra modelo, tokens, custo)."""
    if client is None:
        yield _SpanDummy()
        return
    with client.start_as_current_observation(
        name=name, as_type="generation", **kwargs
    ) as g:
        yield g


def flush(client):
    """Garante o envio dos traces antes do programa terminar."""
    if client is not None:
        client.flush()
