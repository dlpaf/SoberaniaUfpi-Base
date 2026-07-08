# =============================================================================
#   >>> ESCOLHA AQUI O MODELO QUE VOCÊ QUER USAR <<<
#
#   É só trocar o texto entre aspas na linha MODELO logo abaixo por um dos
#   apelidos da lista. Salve o arquivo e rode a pergunta normalmente.
#   (Não precisa mexer em mais nada nem passar --modelo na linha de comando.)
# =============================================================================

MODELO = "openai/gpt-4o-mini"

# =============================================================================
#   OPÇÕES DISPONÍVEIS (copie um apelido para a linha MODELO acima)
#
#   BARATOS  (RECOMENDADO — custam centavos e são confiáveis):
#       gpt5-nano      -> GPT-5 nano          (mais barato)
#       gemini-lite    -> Gemini 2.5 Flash Lite (mais rápido)
#       gpt-mini       -> GPT-4o mini
#       deepseek       -> DeepSeek V3
#       qwen           -> Qwen3 Next 80B
#
#   GRATUITOS  (custo ZERO, mas às vezes dão erro 429 de "muitas requisições"):
#       llama-free     -> Llama 3.3 70B
#       qwen-free      -> Qwen3 Next 80B
#       gptoss-free    -> GPT-OSS 120B
#       gemma-free     -> Gemma 4 31B
#       nemotron-free  -> Nemotron 3 Super 120B
#
#   TOP  (melhor qualidade, mais caros):
#       haiku          -> Claude Haiku 4.5
#       gemini-flash   -> Gemini 2.5 Flash
#       gpt5           -> GPT-5.1
#       sonnet         -> Claude Sonnet 4.5
#
#   Dica: rode "python -m src.main --listar-modelos" para ver a lista com preços.
#   Você também pode colar um id completo do OpenRouter aqui (ex.:
#   "google/gemini-2.5-flash"), se quiser um modelo que não está na lista.
# =============================================================================
