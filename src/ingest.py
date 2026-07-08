"""
Ingestão dos documentos: leitura dos PDFs, chunking e indexação no ChromaDB.

Estratégia de chunking pensada para documentos NORMATIVOS (resoluções): tentamos
respeitar a estrutura em artigos ("Art. 1º", "Art. 2º", ...). Cada artigo vira um
segmento; se o segmento for muito grande, ele é subdividido em janelas com
sobreposição (overlap). Guardamos em metadata o documento de origem e o número do
artigo, o que ajuda tanto na citação da resposta quanto na filtragem no Langfuse.
"""

import re
import uuid

from pypdf import PdfReader

from src import config
from src.embeddings import get_embedder
from src.retrieval import get_collection

log = config.get_logger("ingest")

# Regex que captura o início de um artigo em texto normativo brasileiro.
# Cobre variações como: "Art. 1º", "Art 2", "Art. 10.", "Artigo 3º".
ART_RE = re.compile(r"\bArt(?:igo)?\.?\s*(\d+)\s*[ºo°.\-–]?", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1) Extração de texto (robusta)
# ---------------------------------------------------------------------------
def extrair_texto(pdf_path):
    """
    Extrai o texto de um PDF página a página.

    Retorna (texto_completo, paginas_suspeitas). Uma página é considerada
    "suspeita" quando vem praticamente vazia — indício de conteúdo em imagem/
    tabela escaneada. Nesse caso apenas AVISAMOS no log (não falhamos e não
    fazemos OCR agora), como pedido no escopo do estudo.
    """
    try:
        reader = PdfReader(str(pdf_path))
    except Exception as exc:  # PDF corrompido / ilegível
        log.error("Falha ao abrir '%s': %s", pdf_path.name, exc)
        return "", []

    paginas_texto = []
    paginas_suspeitas = []

    for i, page in enumerate(reader.pages, start=1):
        try:
            txt = page.extract_text() or ""
        except Exception as exc:
            log.warning("Erro extraindo texto da página %d de '%s': %s", i, pdf_path.name, exc)
            txt = ""

        # Heurística simples: página com quase nada de texto provavelmente é
        # imagem/tabela escaneada e precisaria de OCR.
        if len(txt.strip()) < 20:
            paginas_suspeitas.append(i)

        paginas_texto.append(txt)

    if paginas_suspeitas:
        log.warning(
            "'%s': %d página(s) com pouco/nenhum texto (possível imagem/tabela "
            "sem OCR): %s",
            pdf_path.name,
            len(paginas_suspeitas),
            paginas_suspeitas,
        )

    texto_completo = "\n".join(paginas_texto)
    if not texto_completo.strip():
        log.error("'%s': nenhum texto extraível encontrado — documento ignorado.", pdf_path.name)

    return texto_completo, paginas_suspeitas


# ---------------------------------------------------------------------------
# 2) Divisão por artigos + chunking com overlap
# ---------------------------------------------------------------------------
def dividir_por_artigos(texto):
    """
    Divide o texto em segmentos por artigo.

    Retorna uma lista de tuplas (numero_artigo, texto_do_segmento). O trecho
    anterior ao primeiro "Art." (ementa, considerandos, cabeçalho) é retornado
    com numero_artigo = None ("preâmbulo").
    """
    matches = list(ART_RE.finditer(texto))

    # Documento sem marcação de artigos: devolve tudo como um único segmento.
    if not matches:
        return [(None, texto)]

    segmentos = []

    # Preâmbulo: tudo antes do primeiro "Art.".
    preambulo = texto[: matches[0].start()].strip()
    if preambulo:
        segmentos.append((None, preambulo))

    # Cada artigo vai do seu início até o início do próximo.
    for idx, m in enumerate(matches):
        inicio = m.start()
        fim = matches[idx + 1].start() if idx + 1 < len(matches) else len(texto)
        numero = m.group(1)
        trecho = texto[inicio:fim].strip()
        if trecho:
            segmentos.append((numero, trecho))

    return segmentos


def _janelar(texto, tamanho, overlap):
    """Divide um texto grande em janelas de caracteres com sobreposição."""
    if len(texto) <= tamanho:
        return [texto]

    pedacos = []
    passo = max(1, tamanho - overlap)
    inicio = 0
    while inicio < len(texto):
        pedacos.append(texto[inicio : inicio + tamanho])
        inicio += passo
    return pedacos


def gerar_chunks(texto, nome_documento):
    """
    Gera a lista de chunks (dicionários) de um documento já extraído.

    Cada chunk tem: id, texto e metadata (documento, artigo, ordem).
    """
    chunks = []
    ordem = 0

    for numero_artigo, segmento in dividir_por_artigos(texto):
        for pedaco in _janelar(segmento, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
            pedaco = pedaco.strip()
            if len(pedaco) < 20:  # descarta fragmentos irrelevantes
                continue
            chunks.append(
                {
                    "id": str(uuid.uuid4()),
                    "texto": pedaco,
                    "metadata": {
                        "documento": nome_documento,
                        # Chroma não aceita None em metadata -> usamos "preambulo".
                        "artigo": numero_artigo if numero_artigo else "preambulo",
                        "ordem": ordem,
                    },
                }
            )
            ordem += 1

    return chunks


# ---------------------------------------------------------------------------
# 3) Indexação no ChromaDB
# ---------------------------------------------------------------------------
def ingerir(reset=True):
    """
    Lê todos os PDFs de data/documentos/, gera os chunks e indexa no ChromaDB.

    Com reset=True (padrão) a coleção é recriada do zero, evitando duplicatas ao
    rodar a ingestão várias vezes.
    """
    pdfs = sorted(config.DOCUMENTOS_DIR.glob("*.pdf"))
    if not pdfs:
        log.error(
            "Nenhum PDF encontrado em %s. Coloque os documentos lá antes de ingerir.",
            config.DOCUMENTOS_DIR,
        )
        return

    log.info("Encontrados %d PDF(s) para ingestão.", len(pdfs))

    colecao = get_collection(create=True, reset=reset)

    total_chunks = 0
    for pdf in pdfs:
        log.info("Processando: %s", pdf.name)
        texto, _ = extrair_texto(pdf)
        if not texto.strip():
            continue

        chunks = gerar_chunks(texto, pdf.name)
        if not chunks:
            log.warning("'%s': nenhum chunk gerado.", pdf.name)
            continue

        # Indexa em lote. Os embeddings são calculados AQUI (não pelo Chroma)
        # para aplicar o prefixo "passage:" que os modelos e5 exigem nos
        # documentos (ver src/embeddings.py).
        colecao.add(
            ids=[c["id"] for c in chunks],
            documents=[c["texto"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
            embeddings=get_embedder().embed_documentos([c["texto"] for c in chunks]),
        )
        log.info("  -> %d chunks indexados.", len(chunks))
        total_chunks += len(chunks)

    log.info(
        "Ingestão concluída: %d chunks de %d documento(s) na coleção '%s'.",
        total_chunks,
        len(pdfs),
        config.COLLECTION_NAME,
    )


if __name__ == "__main__":
    ingerir()
