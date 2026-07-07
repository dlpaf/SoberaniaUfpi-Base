"""
CLI do SoberanIA UFPI.

Exemplos de uso:

  # 1) Ingestão / indexação dos PDFs (rode isto UMA vez, ou sempre que trocar os docs)
  python -m src.main --ingerir

  # 2) Pergunta única com um modelo específico
  python -m src.main --pergunta "Qual a carga horária mínima de um curso lato sensu?" \\
      --modelo "deepseek/deepseek-chat" --tipo "pos lato sensu" --debug

  # 3) Modo comparação: mesma pergunta e mesmo contexto para vários modelos
  python -m src.main --pergunta "O que caracteriza o mestrado profissional?" \\
      --comparar "meta-llama/llama-3.3-70b-instruct,deepseek/deepseek-chat" \\
      --tipo "pos stricto sensu"
"""

import argparse

from src import config, retrieval, generation, observability as obs, models
from src.meu_modelo import MODELO as MODELO_ESCOLHIDO

log = config.get_logger("main")


def _documentos_fonte(chunks):
    """Lista única dos documentos que originaram os chunks recuperados."""
    return sorted({c["metadata"].get("documento", "?") for c in chunks})


def responder(pergunta, modelos, tipo="geral", k=None, debug=False):
    """
    Executa o pipeline RAG completo para uma pergunta, com um ou mais modelos.

    - Um trace por pergunta no Langfuse.
    - Um span de "retrieval" (compartilhado por todos os modelos).
    - Um span de "generation" por modelo.
    """
    k = k or config.TOP_K
    lf = obs.get_langfuse()

    resultados = []

    # Fazemos o retrieval ANTES de abrir o trace para já conhecermos os
    # documentos-fonte e incluí-los nos atributos de nível de trace (tags e
    # metadata) — é isso que permite filtrar por documento/tipo no dashboard.
    chunks = retrieval.buscar(pergunta, k=k, debug=debug)
    documentos = _documentos_fonte(chunks)
    mensagens = generation.montar_mensagens(pergunta, chunks)

    # Atributos de trace (SDK v4): nome, tags e metadata para filtragem.
    with obs.trace_attributes(
        lf,
        trace_name="rag-soberania-ufpi",
        tags=[tipo] + list(modelos),
        metadata={
            "tipo_pergunta": tipo,
            "documentos_fonte": documentos,
            "top_k": k,
        },
    ):
        with obs.span(lf, name="rag-soberania-ufpi", input=pergunta) as root:

            # ---------------- RETRIEVAL (registro dos chunks recuperados) -------
            with obs.span(lf, name="retrieval", input=pergunta) as s_ret:
                s_ret.update(
                    output=[
                        {
                            "documento": c["metadata"].get("documento"),
                            "artigo": c["metadata"].get("artigo"),
                            "score": c["score"],
                        }
                        for c in chunks
                    ],
                    metadata={
                        "num_chunks": len(chunks),
                        "documentos_fonte": documentos,
                        "scores": [c["score"] for c in chunks],
                    },
                )

            # ---------------- GENERATION (um span por modelo) ------------------
            for modelo in modelos:
                log.info("Gerando resposta com o modelo: %s", modelo)
                with obs.generation(
                    lf,
                    name="generation",
                    model=modelo,
                    input=mensagens,
                    model_parameters={"temperature": 0.1},
                ) as g:
                    try:
                        r = generation.chamar_modelo(mensagens, modelo)
                    except Exception as exc:
                        log.error("Erro ao chamar '%s': %s", modelo, exc)
                        g.update(
                            output=f"[ERRO] {exc}",
                            level="ERROR",
                            status_message=str(exc)[:500],
                        )
                        resultados.append({"modelo": modelo, "erro": str(exc)})
                        continue

                    # Registra métricas no span de geração.
                    usage_details = {}
                    if r["prompt_tokens"] is not None:
                        usage_details["input"] = r["prompt_tokens"]
                    if r["completion_tokens"] is not None:
                        usage_details["output"] = r["completion_tokens"]
                    if r["total_tokens"] is not None:
                        usage_details["total"] = r["total_tokens"]

                    g.update(
                        output=r["resposta"],
                        usage_details=usage_details or None,
                        cost_details={"total": r["custo"]} if r["custo"] is not None else None,
                        metadata={"latencia_s": r["latencia"]},
                    )
                    resultados.append(r)

            # Saída do trace = resposta do primeiro modelo bem-sucedido.
            primeira_ok = next((r for r in resultados if "resposta" in r), None)
            if primeira_ok:
                root.update(output=primeira_ok["resposta"])

    obs.flush(lf)
    return chunks, resultados


# ---------------------------------------------------------------------------
# Impressão amigável no terminal
# ---------------------------------------------------------------------------
def _fmt_custo(c):
    return f"${c:.6f}" if isinstance(c, (int, float)) else "n/d"


def imprimir_resultado_unico(r):
    print("\n" + "#" * 78)
    print(f"# MODELO: {r['modelo']}")
    print("#" * 78)
    print(f"\n{r['resposta']}\n")
    print("-" * 78)
    print(
        f"tokens: prompt={r['prompt_tokens']} | completion={r['completion_tokens']} "
        f"| total={r['total_tokens']}  |  custo={_fmt_custo(r['custo'])}  "
        f"|  latência={r['latencia']}s"
    )
    print("-" * 78 + "\n")


def imprimir_comparacao(resultados):
    print("\n" + "#" * 78)
    print("# MODO COMPARAÇÃO — mesma pergunta e mesmo contexto")
    print("#" * 78)
    for r in resultados:
        print("\n" + "=" * 78)
        if "erro" in r:
            print(f"MODELO: {r['modelo']}  ->  ERRO: {r['erro']}")
            continue
        print(f"MODELO: {r['modelo']}")
        print("=" * 78)
        print(f"\n{r['resposta']}\n")
        print(
            f"[tokens total={r['total_tokens']} | custo={_fmt_custo(r['custo'])} "
            f"| latência={r['latencia']}s]"
        )

    # Tabela-resumo lado a lado.
    print("\n" + "#" * 78)
    print("# RESUMO COMPARATIVO")
    print("#" * 78)
    print(f"{'modelo':<45} {'tokens':>8} {'custo':>12} {'latência':>10}")
    print("-" * 78)
    for r in resultados:
        if "erro" in r:
            print(f"{r['modelo']:<45} {'ERRO':>8} {'-':>12} {'-':>10}")
        else:
            print(
                f"{r['modelo']:<45} {str(r['total_tokens']):>8} "
                f"{_fmt_custo(r['custo']):>12} {str(r['latencia']) + 's':>10}"
            )
    print("-" * 78 + "\n")


# ---------------------------------------------------------------------------
# Modo CHAT interativo (várias perguntas na mesma sessão)
# ---------------------------------------------------------------------------
AJUDA_CHAT = """
Comandos do chat:
  /ajuda                mostra esta ajuda
  /modelo <apelido>     troca o modelo (ex.: /modelo deepseek). Sem nome, mostra o atual
  /modelos              lista os apelidos de modelos disponíveis
  /tipo <tipo>          define o tipo da pergunta p/ o Langfuse (ex.: /tipo graduacao)
  /debug                liga/desliga a exibição dos trechos recuperados
  /sair                 encerra o chat (ou Ctrl+D / Ctrl+C)

Qualquer outra coisa que você digitar é tratada como uma pergunta ao RAG.
"""


def _imprimir_resposta_chat(r):
    """Impressão enxuta da resposta no modo chat."""
    print("\n" + "-" * 78)
    print(r["resposta"])
    print("-" * 78)
    print(
        f"[{r['modelo']} | tokens={r['total_tokens']} | "
        f"custo={_fmt_custo(r['custo'])} | {r['latencia']}s]"
    )


def chat(modelo_inicial, tipo="geral", debug=False):
    """Loop de chat interativo: mantém o modelo carregado e aceita comandos."""
    modelo_atual = modelo_inicial  # pode ser apelido ou id completo

    print("=" * 78)
    print("  SoberanIA UFPI — chat interativo (resoluções da UFPI)")
    print("=" * 78)
    print(f"Modelo atual : {models.resolver(modelo_atual)}")
    print(f"Tipo         : {tipo}")
    print("Digite sua pergunta e Enter. Use /ajuda para ver os comandos.")

    # "Aquece" o retrieval uma vez (carrega o modelo de embeddings agora, não na
    # primeira pergunta) para a experiência ficar mais fluida.
    try:
        retrieval.get_collection(create=False)
    except Exception as exc:
        print(f"\n[ERRO] Não consegui abrir a base vetorial: {exc}")
        print("Você já rodou a ingestão?  ->  python -m src.main --ingerir")
        return

    while True:
        try:
            rotulo = models.resolver(modelo_atual).split("/")[-1][:22]
            entrada = input(f"\n[{rotulo}] pergunta> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAté mais! 👋")
            break

        if not entrada:
            continue

        # ---- comandos (começam com /) ----
        if entrada in ("/sair", "/exit", "/quit"):
            print("Até mais! 👋")
            break
        if entrada == "/ajuda":
            print(AJUDA_CHAT)
            continue
        if entrada == "/modelos":
            models.listar()
            continue
        if entrada == "/debug":
            debug = not debug
            print(f"debug = {'LIGADO' if debug else 'desligado'}")
            continue
        if entrada.startswith("/modelo"):
            partes = entrada.split(maxsplit=1)
            if len(partes) == 2:
                modelo_atual = partes[1].strip()
                print(f"✅ Modelo agora é: {models.resolver(modelo_atual)}")
            else:
                print(f"Modelo atual: {models.resolver(modelo_atual)}")
            continue
        if entrada.startswith("/tipo"):
            partes = entrada.split(maxsplit=1)
            if len(partes) == 2:
                tipo = partes[1].strip()
                print(f"✅ Tipo agora é: {tipo}")
            else:
                print(f"Tipo atual: {tipo}")
            continue
        if entrada.startswith("/"):
            print("Comando não reconhecido. Use /ajuda.")
            continue

        # ---- pergunta normal ----
        try:
            _, resultados = responder(
                pergunta=entrada,
                modelos=[models.resolver(modelo_atual)],
                tipo=tipo,
                debug=debug,
            )
        except Exception as exc:
            print(f"[ERRO] {exc}")
            continue

        if resultados and "resposta" in resultados[0]:
            _imprimir_resposta_chat(resultados[0])
        elif resultados and "erro" in resultados[0]:
            print(f"\n[ERRO ao chamar o modelo] {resultados[0]['erro']}")
            print("Dica: troque de modelo com /modelo (ex.: /modelo deepseek).")


# ---------------------------------------------------------------------------
# Entrada da linha de comando
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="SoberanIA UFPI — RAG sobre resoluções da UFPI (Langfuse + OpenRouter)."
    )
    parser.add_argument("--ingerir", action="store_true", help="Roda a ingestão/indexação dos PDFs.")
    parser.add_argument("--reset", action="store_true", help="Recria a coleção do zero na ingestão (padrão: sim).")
    parser.add_argument("--listar-modelos", action="store_true", help="Lista os apelidos de modelos e grupos disponíveis.")
    parser.add_argument("--chat", action="store_true", help="Inicia o chat interativo (também é o padrão quando não há --pergunta).")
    parser.add_argument("--pergunta", type=str, help="Pergunta única (modo não-interativo).")
    parser.add_argument("--modelo", type=str, default=None, help="(Opcional) Modelo para geração: apelido ou id. Se omitido, usa o de src/meu_modelo.py.")
    parser.add_argument("--comparar", type=str, help="Modo comparação: apelidos/ids/grupos separados por vírgula (ex.: 'free' ou 'deepseek,haiku,sonnet').")
    parser.add_argument("--tipo", type=str, default="geral", help="Tipo da pergunta (ex.: graduacao, pos lato sensu, pos stricto sensu).")
    parser.add_argument("--top-k", type=int, default=config.TOP_K, help="Quantidade de chunks recuperados.")
    parser.add_argument("--debug", action="store_true", help="Mostra os chunks recuperados no terminal.")
    args = parser.parse_args()

    # 1) Listar modelos disponíveis
    if args.listar_modelos:
        models.listar()
        return

    # 2) Ingestão
    if args.ingerir:
        from src.ingest import ingerir

        ingerir(reset=True)
        return

    # 3) Chat interativo — é o padrão quando não há --pergunta (nem comparação).
    if args.chat or (not args.pergunta and not args.comparar):
        modelo_inicial = args.modelo or MODELO_ESCOLHIDO
        chat(modelo_inicial=modelo_inicial, tipo=args.tipo, debug=args.debug)
        return

    # 4) Pergunta única (não-interativa)
    # Resolve apelidos e grupos para ids completos do OpenRouter.
    if args.comparar:
        modelos = models.resolver_lista(args.comparar.split(","))
    else:
        # Sem --modelo na linha de comando? Usa o escolhido em src/meu_modelo.py.
        escolha = args.modelo or MODELO_ESCOLHIDO
        modelos = [models.resolver(escolha)]
        origem = "--modelo" if args.modelo else "src/meu_modelo.py"
        print(f"\n🔹 Modelo em uso: {modelos[0]}  (definido em {origem})\n")

    _, resultados = responder(
        pergunta=args.pergunta,
        modelos=modelos,
        tipo=args.tipo,
        k=args.top_k,
        debug=args.debug,
    )

    if len(modelos) > 1:
        imprimir_comparacao(resultados)
    elif resultados and "erro" not in resultados[0]:
        imprimir_resultado_unico(resultados[0])


if __name__ == "__main__":
    main()
