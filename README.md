# SoberanIA UFPI — protótipo de estudo (RAG + Langfuse + OpenRouter)

Protótipo de pesquisa (grupo de mestrado) para estudar duas ferramentas
aplicadas a um **RAG** (Retrieval-Augmented Generation) especializado em
documentos institucionais da **Universidade Federal do Piauí (UFPI)**:

- **OpenRouter** — gateway que dá acesso a vários modelos de LLM por uma API
  compatível com a da OpenAI.
- **Langfuse** — observabilidade/tracing das chamadas ao LLM (retrieval +
  generation, com tokens, custo e latência).

Execução **100% local** (embeddings e vector store na sua máquina), usando
apenas serviços cloud **gratuitos** (Langfuse Cloud e OpenRouter). Sem Docker,
sem servidor próprio.

---

## Como funciona (pipeline)

```
PDFs (data/documentos)
   │  ingest.py  → extrai texto, quebra por artigos (chunking + overlap)
   ▼
ChromaDB (data/chroma_db)   ← embeddings locais (multilingual-e5-large)
   │  retrieval.py → busca HÍBRIDA: vetorial + BM25, fusão RRF, top-k trechos
   ▼
generation.py → prompt (system + contexto) → OpenRouter → resposta citando fontes
   │
   ▼
Langfuse: 1 trace por pergunta (span de retrieval + span de generation)
```

---

## 1. Instalação

Use **Python 3.10** (recomendado). Versões muito novas — como a 3.13/3.14 —
ainda podem não ter pacotes prontos de `torch`/`sentence-transformers`.

### Criar e ativar o ambiente virtual (venv) com Python 3.10

```bash
cd openrouter-demo

# 1) cria o venv usando explicitamente o Python 3.10
python3.10 -m venv .venv

# 2) ativa o venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3) confira que a versão ativa é a 3.10
python --version                   # deve mostrar: Python 3.10.x

# 4) instala as dependências dentro do venv
pip install --upgrade pip
pip install -r requirements.txt
```

> Para **sair** do venv depois, use `deactivate`. Toda vez que voltar a mexer no
> projeto, ative de novo com `source .venv/bin/activate`.

> Não tem o `python3.10`? No macOS: `brew install python@3.10` (depois use
> `/opt/homebrew/bin/python3.10 -m venv .venv`). No Ubuntu/Debian:
> `sudo apt install python3.10 python3.10-venv`.

> Na **primeira** execução, o `sentence-transformers` baixa o modelo de
> embeddings (~1 GB). É automático e acontece só uma vez.

---

## 2. Onde colocar os PDFs

Coloque os documentos em **`data/documentos/`**. (Neste protótipo já estão lá:
Resolução 177/2021, Resolução CEPEX 100/2019 — Lato Sensu, e Resolução CEPEX
658/2024 — Stricto Sensu. Você pode adicionar um 4º, ex.: o regulamento de
graduação.)

```
data/documentos/
├── RESOLUO N 177 - ATUALIZADA - 2021.pdf
├── Resoluo 100_2019_CEPEX - Lato Sensu.pdf
└── Res_CEPEX_658_-_2024_-_Regulamenta_Pós_Graduação_Stricto_Sensu.pdf
```

Os PDFs **não** são enviados ao GitHub (estão no `.gitignore`) e, como os
embeddings são locais, também **não** saem da sua máquina.

> Se algum PDF tiver páginas em imagem/tabela (sem texto selecionável), a
> ingestão **avisa no log** quais páginas vieram vazias — sem quebrar e sem
> fazer OCR (fora do escopo por enquanto).

---

## 3. Onde colar as chaves de API (arquivo `.env`)

As chaves ficam **só** no arquivo `.env` (que **não** vai para o GitHub). Já
existe um `.env` pronto com marcadores — basta substituir os valores:

| Variável              | Onde obter                                                        |
|-----------------------|-------------------------------------------------------------------|
| `OPENROUTER_API_KEY`  | Conta grátis em https://openrouter.ai → **Keys** (`sk-or-v1-...`) |
| `LANGFUSE_PUBLIC_KEY` | Conta grátis em https://cloud.langfuse.com → **Settings → API Keys** (`pk-lf-...`) |
| `LANGFUSE_SECRET_KEY` | mesma tela do Langfuse (`sk-lf-...`)                              |
| `LANGFUSE_BASE_URL`   | `https://cloud.langfuse.com` (EU) ou `https://us.cloud.langfuse.com` (US) |

Abra o arquivo `.env` e troque:

```dotenv
OPENROUTER_API_KEY=COLE_AQUI_SUA_CHAVE_OPENROUTER
LANGFUSE_PUBLIC_KEY=COLE_AQUI_SUA_PUBLIC_KEY_LANGFUSE
LANGFUSE_SECRET_KEY=COLE_AQUI_SUA_SECRET_KEY_LANGFUSE
```

> Se você deixar as chaves do Langfuse em branco, o RAG **ainda funciona** —
> apenas sem enviar traces (aparece um aviso no log). Já a chave do OpenRouter
> é obrigatória para gerar respostas.

---

## 4. Rodar

### 4.1 Ingestão / indexação (rode UMA vez, ou ao trocar os PDFs)

```bash
python -m src.main --ingerir
```

Isso lê os PDFs, faz o chunking por artigo e grava a base vetorial em
`data/chroma_db/`.

### 4.2 Chat interativo (jeito mais fácil de testar)

Inicie o chat e faça **quantas perguntas quiser** na mesma sessão (o modelo de
embeddings carrega só uma vez):

```bash
python -m src.main            # sem argumentos = já abre o chat
# ou, equivalente:
python -m src.main --chat
```

Dentro do chat você digita a pergunta e aperta Enter. Há comandos úteis para
**testar a troca de modelos sem sair**:

```
/modelo deepseek     troca o modelo na hora (apelido ou id completo)
/modelo              mostra o modelo atual
/modelos             lista todos os apelidos/preços
/tipo graduacao      define o tipo da pergunta (metadado no Langfuse)
/debug               liga/desliga a exibição dos trechos recuperados
/ajuda               lista os comandos
/sair                encerra (ou Ctrl+D / Ctrl+C)
```

O modelo inicial é o definido em `src/meu_modelo.py` (padrão: `llama-free`).
Cada resposta mostra uma linha compacta com modelo, tokens, custo e latência, e
cada pergunta vira um trace no Langfuse.

> Os modelos `:free` caem em **429** com frequência (limite compartilhado). Se
> acontecer, o chat avisa na hora — é só trocar com `/modelo deepseek` (ou outro
> do grupo `baratos`) e repetir a pergunta.

### 4.3 Pergunta única (modo não-interativo / scripts)

**Qual modelo será usado?** O jeito mais simples: abra o arquivo
**`src/meu_modelo.py`** e troque a linha `MODELO = "deepseek"` pelo apelido que
quiser (a lista de opções está comentada no próprio arquivo). Salve e rode:

```bash
python -m src.main \
  --pergunta "Qual a carga horária mínima de um curso de pós-graduação lato sensu?" \
  --tipo "pos lato sensu" \
  --debug
```

Ao rodar, o programa **sempre imprime qual modelo está usando**, por exemplo:

```
🔹 Modelo em uso: deepseek/deepseek-chat  (definido em src/meu_modelo.py)
```

- `--debug` mostra no terminal os trechos recuperados e de qual documento vieram.
- `--tipo` vira metadado no Langfuse (ex.: `graduacao`, `pos lato sensu`,
  `pos stricto sensu`) para filtrar depois no dashboard.
- `--top-k` ajusta quantos trechos são recuperados (padrão 5).
- `--modelo <apelido>` é **opcional** — só use se quiser trocar o modelo apenas
  naquela execução, sem editar o arquivo.

### 4.4 Troca rápida de modelo (apelidos e grupos)

Para não digitar os ids longos do OpenRouter, o projeto tem um **catálogo com
apelidos curtos** (`src/models.py`). Veja todos com:

```bash
python -m src.main --listar-modelos
```

Isso lista modelos **gratuitos** (`:free`), **baratos** (pagos, centavos) e
**top**, além de **grupos** prontos. Use o apelido no lugar do id:

```bash
# modelo único por apelido
python -m src.main --pergunta "..." --modelo deepseek
python -m src.main --pergunta "..." --modelo gemini-lite
```

> Você também pode passar **qualquer id completo** do OpenRouter (ex.:
> `--modelo google/gemini-2.5-flash`), mesmo que não esteja no catálogo.

### 4.5 Modo comparação (mesma pergunta e mesmo contexto, vários modelos)

Aceita apelidos, ids completos **ou o nome de um grupo** (`free`, `baratos`, `top`):

```bash
# compara 3 modelos baratos por apelido
python -m src.main \
  --pergunta "O que caracteriza o mestrado profissional?" \
  --comparar "gpt5-nano,deepseek,gemini-lite" \
  --tipo "pos stricto sensu"

# roda um grupo inteiro de uma vez
python -m src.main --pergunta "..." --comparar baratos --tipo "graduacao"
python -m src.main --pergunta "..." --comparar free    --tipo "pos lato sensu"
```

Imprime a resposta de cada modelo e uma **tabela-resumo** com tokens, custo
estimado e latência lado a lado.

> Dica: os modelos do grupo `free` frequentemente retornam **429** (rate-limit).
> Para testes reproduzíveis, prefira o grupo `baratos` (fração de centavo por
> pergunta).

### 4.6 Interface web de chat (frontend de testes)

Além do CLI, há uma interface de chat no navegador (estilo ChatGPT/Claude) para
testar o RAG manualmente: mostra o **modelo que respondeu** cada mensagem
(badge no topo + rodapé da mensagem) e as **métricas** por resposta (latência,
tokens e custo estimado). Cada pergunta gera um trace no Langfuse, igual ao CLI.

São **2 comandos**, em **2 terminais** (ambos a partir da raiz do projeto):

```bash
# Terminal 1 — backend (API FastAPI na porta 8000)
source .venv/bin/activate
uvicorn src.api:app --reload --port 8000
```

```bash
# Terminal 2 — frontend (arquivos estáticos na porta 5500)
python3 -m http.server 5500 --directory frontend
```

Depois abra **http://localhost:5500** no navegador e pergunte à vontade.

Observações:

- **Troca de modelo sem reiniciar nada**: use o dropdown no topo do chat — a
  seleção vale para a próxima pergunta (o catálogo vem de `src/models.py`).
  Sem seleção, o backend usa o padrão de `src/meu_modelo.py`. Para testar um
  modelo fora do catálogo, adicione o id em `src/models.py` (o `--reload`
  aplica na hora) ou chame `POST /chat` com o campo `modelo` pelo Swagger.
- O histórico do chat **não persiste**: recarregar a página zera a conversa
  (é proposital, é só uma ferramenta de testes).
- A API tem documentação automática em http://localhost:8000/docs (Swagger),
  útil para testar o endpoint sem o frontend.
- Se aparecer "API offline" no topo, o backend não está rodando (Terminal 1).

### 4.7 Ver no Langfuse

Abra https://cloud.langfuse.com → seu projeto → **Tracing**. Cada pergunta é um
trace com os spans `retrieval` (chunks + scores) e `generation` (prompt,
resposta, modelo, tokens, custo, latência).

---

## Estrutura do projeto

```
openrouter-demo/
├── src/
│   ├── config.py          # variáveis de ambiente e parâmetros
│   ├── embeddings.py       # embeddings (local por padrão; OpenAI opcional)
│   ├── ingest.py           # leitura dos PDFs, chunking por artigo, indexação
│   ├── retrieval.py        # busca top-k no ChromaDB
│   ├── generation.py       # chamada ao OpenRouter + prompt anti-alucinação
│   ├── observability.py    # integração com Langfuse (funciona sem, se faltar chave)
│   ├── main.py             # CLI (ingestão, pergunta única, comparação)
│   └── api.py              # API HTTP (FastAPI) que expõe o RAG para o frontend
├── frontend/
│   └── index.html          # chat web de testes (HTML + JS puro, sem build)
├── data/
│   ├── documentos/         # PDFs de entrada (ignorados pelo Git)
│   └── chroma_db/          # base vetorial persistida (ignorada pelo Git)
├── requirements.txt
├── .env.example            # modelo de variáveis (com chaves mascaradas)
├── .env                    # SUAS chaves (NÃO vai para o Git)
├── .gitignore
└── README.md
```

---

## Configurações úteis (`.env`)

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `EMBEDDING_BACKEND` | `local` | `local` (sentence-transformers) ou `openai` |
| `EMBEDDING_MODEL_LOCAL` | `intfloat/multilingual-e5-large` | modelo multilíngue (PT-BR) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1200` / `200` | tamanho e sobreposição dos chunks |
| `TOP_K` | `8` | trechos recuperados por pergunta |

> **Trocou o modelo de embeddings (ou atualizou o projeto)?** Rode a ingestão de
> novo (`python -m src.main --ingerir`): os vetores da base precisam ser
> recalculados com o mesmo modelo usado na busca. A busca é **híbrida**
> (vetorial + BM25 com fusão RRF, ver `src/retrieval.py`) — a parte lexical
> garante termos exatos do domínio, como "stricto sensu" ou números de artigo.
| `DEFAULT_MODEL` | `meta-llama/llama-3.3-70b-instruct` | modelo de geração padrão |
| `FREE_MODEL` | `...:free` | modelo gratuito para testes sem custo |

---

## Solução de problemas

- **`Error code: 429 ... temporarily rate-limited upstream` (modelo `:free`)** —
  os modelos gratuitos do OpenRouter compartilham um limite baixo e caem em
  rate-limit com frequência. Para testes confiáveis, use um modelo pago barato
  (ex.: `deepseek/deepseek-chat`, fração de centavo por pergunta) ou adicione a
  sua própria chave do provedor em https://openrouter.ai/settings/integrations.

- **Traces não aparecem no Langfuse** — confirme a **região**: chaves criadas em
  `us.cloud.langfuse.com` só funcionam com `LANGFUSE_BASE_URL=https://us.cloud.langfuse.com`
  (e o mesmo para a região EU). Se as chaves estiverem em branco, o RAG roda sem
  tracing (aparece um aviso no log).

- **SDK do Langfuse** — este projeto usa o **SDK v4** (`langfuse>=4.0.0`), cuja
  API é `start_as_current_observation` + `propagate_attributes` (ver
  `src/observability.py`).

## Subindo para o GitHub

O `.gitignore` já protege suas chaves (`.env`), os PDFs institucionais e a base
vetorial. Só o `.env.example` (com valores mascarados) é versionado.

```bash
git init
git add .
git status          # confira: o .env NÃO deve aparecer na lista
git commit -m "SoberanIA UFPI: protótipo RAG (Langfuse + OpenRouter)"
```

> Antes do primeiro `git add`, confirme com `git status` que **`.env` não está
> listado**. Se estiver, revise o `.gitignore`.
