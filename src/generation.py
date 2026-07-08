"""
Geração da resposta via OpenRouter (API compatível com a da OpenAI).

Aqui montamos o prompt final (system + contexto recuperado + pergunta) e chamamos
o modelo escolhido. Retornamos, além da resposta, os metadados úteis para
observabilidade: tokens, custo estimado e latência.
"""

import time

from openai import OpenAI

from src import config

log = config.get_logger("generation")

# Prompt de sistema: define o papel de especialista em resoluções da UFPI e as
# regras anti-alucinação (responder só com base nos trechos e admitir quando não
# souber). Isso é essencial em domínio normativo/acadêmico. Saudações e conversa
# social são exceção: o assistente responde com simpatia, sem exigir contexto.
SYSTEM_PROMPT = """Você é o SoberanIA, um assistente especialista em resoluções e \
regulamentos institucionais da Universidade Federal do Piauí (UFPI).

Regras que você DEVE seguir:
1. Para perguntas sobre normas, regras, prazos ou procedimentos da UFPI, responda \
SOMENTE com base nos TRECHOS DE CONTEXTO fornecidos abaixo. Não use conhecimento \
externo sobre outras universidades ou regras genéricas.
2. Sempre que possível, cite a fonte entre parênteses no formato \
(documento, Art. X) usando os metadados dos trechos.
3. Se a informação normativa necessária NÃO estiver nos trechos fornecidos, diga \
claramente: "Não encontrei essa informação nos documentos fornecidos." Não \
invente regras, prazos, números ou artigos.
4. Saudações e conversa social ("bom dia", "obrigado", "quem é você?") NÃO são \
perguntas normativas: responda de forma simpática e breve, sem usar os trechos, \
apresentando-se e convidando a pessoa a perguntar sobre as resoluções da UFPI.
5. Seja objetivo, em português, e preserve os termos técnicos das resoluções \
(graduação, pós-graduação lato sensu, stricto sensu, etc.).
"""


def get_client():
    """Cria o cliente OpenAI apontando para o OpenRouter."""
    if not config.OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY não configurada. Preencha a chave no arquivo .env."
        )
    return OpenAI(
        base_url=config.OPENROUTER_BASE_URL,
        api_key=config.OPENROUTER_API_KEY,
        # max_retries baixo: modelos :free costumam responder 429 com um
        # Retry-After longo; sem isso o chat trava ~1 min antes de falhar.
        # Ao tomar 429, é melhor falhar rápido e trocar de modelo (/modelo).
        max_retries=config.OPENROUTER_MAX_RETRIES,
        # Cabeçalhos opcionais (aparecem no dashboard/ranking do OpenRouter).
        default_headers={
            "HTTP-Referer": config.OPENROUTER_SITE_URL,
            "X-Title": config.OPENROUTER_APP_NAME,
        },
    )


def montar_mensagens(pergunta, chunks):
    """
    Monta a lista de mensagens (system + user) com o contexto recuperado.

    Cada trecho é rotulado com documento e artigo para que o modelo consiga citar
    a fonte corretamente.
    """
    partes = []
    for i, c in enumerate(chunks, start=1):
        doc = c["metadata"].get("documento", "?")
        art = c["metadata"].get("artigo", "?")
        partes.append(f"[Trecho {i} | documento: {doc} | artigo: {art}]\n{c['texto']}")

    contexto = "\n\n".join(partes) if partes else "(nenhum trecho recuperado)"

    user_prompt = (
        "TRECHOS DE CONTEXTO:\n"
        f"{contexto}\n\n"
        "--------------------------------\n"
        f"PERGUNTA: {pergunta}\n\n"
        "Responda seguindo estritamente as regras do sistema."
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def chamar_modelo(mensagens, modelo, temperature=0.1):
    """
    Chama o modelo no OpenRouter e retorna um dicionário com resposta e métricas.

    Campos retornados: resposta, modelo, prompt_tokens, completion_tokens,
    total_tokens, custo (USD, quando o OpenRouter informa) e latencia (segundos).
    """
    client = get_client()

    inicio = time.time()
    completion = client.chat.completions.create(
        model=modelo,
        messages=mensagens,
        temperature=temperature,
        # Pede ao OpenRouter para incluir o custo real da chamada no usage.
        extra_body={"usage": {"include": True}},
    )
    latencia = round(time.time() - inicio, 3)

    resposta = completion.choices[0].message.content or ""

    # usage pode não existir em alguns modelos; tratamos com segurança.
    usage = getattr(completion, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
    completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
    total_tokens = getattr(usage, "total_tokens", None) if usage else None
    # O OpenRouter devolve o custo (em USD) dentro de usage quando pedimos include.
    custo = getattr(usage, "cost", None) if usage else None

    return {
        "resposta": resposta,
        "modelo": modelo,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "custo": custo,
        "latencia": latencia,
    }
