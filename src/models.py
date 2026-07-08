"""
Catálogo de modelos para teste rápido no OpenRouter.

Objetivo: trocar de modelo pelo TERMINAL usando um apelido curto (ex.: "deepseek"
em vez de "deepseek/deepseek-chat"), e rodar grupos inteiros de uma vez no modo
comparação (ex.: --comparar free roda todos os gratuitos).

Você também pode passar QUALQUER id completo do OpenRouter (contendo "/") mesmo
que não esteja aqui — o apelido é só uma conveniência.

Referência de modelos e preços: https://openrouter.ai/models
"""

from src import config

# alias curto -> (id_completo_openrouter, categoria, descrição)
# categorias: "free" (grátis, mas rate-limit baixo), "barato" (pago, centavos),
#             "top" (mais caro, referência de qualidade)
# Preços (in/out por milhão de tokens) conferidos na API do OpenRouter em jul/2026.
# Como o catálogo do OpenRouter muda com frequência, use --listar-modelos e, se um
# id sair de linha, confira https://openrouter.ai/models (ou passe outro id).
MODELOS = {
    # ---- Gratuitos (:free) — custo zero, porém com limite de requisições baixo --
    "llama-free":    ("meta-llama/llama-3.3-70b-instruct:free",   "free", "Llama 3.3 70B (grátis)"),
    "qwen-free":     ("qwen/qwen3-next-80b-a3b-instruct:free",    "free", "Qwen3 Next 80B (grátis)"),
    "gptoss-free":   ("openai/gpt-oss-120b:free",                 "free", "GPT-OSS 120B (grátis)"),
    "gemma-free":    ("google/gemma-4-31b-it:free",               "free", "Gemma 4 31B (grátis)"),
    "nemotron-free": ("nvidia/nemotron-3-super-120b-a12b:free",   "free", "Nemotron 3 Super 120B (grátis)"),

    # ---- Baratos (pagos, fração de centavo) — confiáveis, limite alto ----------
    "gpt5-nano":     ("openai/gpt-5-nano",                    "barato", "GPT-5 nano  (in$0.05/out$0.40 por Mtok)"),
    "qwen":          ("qwen/qwen3-next-80b-a3b-instruct",     "barato", "Qwen3 Next 80B  (in$0.09/out$1.10)"),
    "gemini-lite":   ("google/gemini-2.5-flash-lite",        "barato", "Gemini 2.5 Flash Lite  (in$0.10/out$0.40)"),
    "gpt-mini":      ("openai/gpt-4o-mini",                  "barato", "GPT-4o mini  (in$0.15/out$0.60)"),
    "deepseek":      ("deepseek/deepseek-chat",              "barato", "DeepSeek V3  (in$0.20/out$0.80)"),
    "deepseek-v32":  ("deepseek/deepseek-v3.2",              "barato", "DeepSeek V3.2  (in$0.23/out$0.34)"),
    "deepseek-v4":   ("deepseek/deepseek-v4-flash",          "barato", "DeepSeek V4 Flash  (in$0.09/out$0.18)"),

    # ---- Top (mais caros) — referência de qualidade ----------------------------
    "haiku":         ("anthropic/claude-haiku-4.5",   "top", "Claude Haiku 4.5  (in$1/out$5)"),
    "gemini-flash":  ("google/gemini-2.5-flash",      "top", "Gemini 2.5 Flash  (in$0.30/out$2.50)"),
    "gpt5":          ("openai/gpt-5.1",               "top", "GPT-5.1  (in$1.25/out$10)"),
    "sonnet":        ("anthropic/claude-sonnet-4.5",  "top", "Claude Sonnet 4.5  (in$3/out$15)"),
}

# Grupos prontos para o modo comparação (--comparar <grupo>).
GRUPOS = {
    "free":    ["llama-free", "qwen-free", "gptoss-free", "gemma-free", "nemotron-free"],
    "baratos": ["gpt5-nano", "qwen", "gemini-lite", "gpt-mini", "deepseek"],
    "top":     ["haiku", "gemini-flash", "gpt5", "sonnet"],
}


def resolver(nome):
    """Converte um apelido em id completo. Se já for um id (tem '/'), devolve como está."""
    nome = nome.strip()
    if nome in MODELOS:
        return MODELOS[nome][0]
    return nome  # assume id completo do OpenRouter


def resolver_lista(itens):
    """
    Resolve uma lista de itens que podem ser: apelido, id completo ou nome de GRUPO.

    Grupos são expandidos; duplicatas são removidas preservando a ordem.
    """
    ids = []
    for item in itens:
        item = item.strip()
        if not item:
            continue
        if item in GRUPOS:  # expande o grupo
            for alias in GRUPOS[item]:
                ids.append(resolver(alias))
        else:
            ids.append(resolver(item))

    # remove duplicatas mantendo a ordem
    vistos = set()
    unicos = []
    for i in ids:
        if i not in vistos:
            vistos.add(i)
            unicos.append(i)
    return unicos


def listar():
    """Imprime o catálogo de apelidos, ids e grupos no terminal."""
    print("\n=== MODELOS DISPONÍVEIS (apelido -> id OpenRouter) ===")
    for cat in ("free", "barato", "top"):
        titulo = {"free": "GRATUITOS (custo zero, rate-limit baixo)",
                  "barato": "BARATOS (pagos, centavos)",
                  "top": "TOP (mais caros)"}[cat]
        print(f"\n[{titulo}]")
        for alias, (mid, categoria, desc) in MODELOS.items():
            if categoria == cat:
                print(f"  {alias:<14} -> {mid:<45} {desc}")

    print("\n=== GRUPOS (para --comparar <grupo>) ===")
    for g, aliases in GRUPOS.items():
        print(f"  {g:<10} = {', '.join(aliases)}")

    print(f"\nModelo padrão atual (.env DEFAULT_MODEL): {config.DEFAULT_MODEL}")
    print(
        "\nDica: você também pode passar qualquer id completo do OpenRouter "
        "(ex.: 'x-ai/grok-2') mesmo que não esteja na lista.\n"
    )
