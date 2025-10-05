# llm_manager.py
import os

def _env_or_secret(key, default=None):
    # tenta variáveis de ambiente, senão st.secrets (Streamlit) será lido no app principal se necessário
    return os.environ.get(key, default)

def init_groq():
    """
    Instancia cliente Groq (Mixtral ou outro).
    Exige a variável de ambiente GROQ_API_KEY (ou definida via st.secrets).
    """
    try:
        from langchain_groq import ChatGroq
    except Exception as e:
        raise ImportError("langchain_groq não disponível. Instale 'langchain-groq' no environment.") from e

    api_key = _env_or_secret("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY não encontrada. Defina a variável de ambiente ou st.secrets['GROQ_API_KEY'].")

    model = _env_or_secret("GROQ_MODEL", "mixtral-8x7b")
    # ChatGroq contrutor pode variar entre versões; ajustável conforme SDK
    return ChatGroq(model=model, api_key=api_key, temperature=float(_env_or_secret("LLM_TEMPERATURE", "0")))

def init_openai():
    try:
        from langchain_openai import ChatOpenAI
    except Exception as e:
        raise ImportError("langchain_openai não disponível. Instale o pacote correto.") from e

    api_key = _env_or_secret("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY não encontrada. Defina a variável de ambiente ou st.secrets['OPENAI_API_KEY'].")

    model = _env_or_secret("OPENAI_MODEL", "gpt-4o")
    return ChatOpenAI(model_name=model, openai_api_key=api_key, temperature=float(_env_or_secret("LLM_TEMPERATURE", "0")))

def init_ollama():
    try:
        from langchain_community.chat_models import ChatOllama
    except Exception as e:
        raise ImportError("langchain-community não disponível. Instale 'langchain-community' ou equivalente.") from e

    model = _env_or_secret("OLLAMA_MODEL", "llama3")
    # ChatOllama pode aceitar `base_url` ou `host`; ajuste conforme sua instalação do Ollama
    base_url = _env_or_secret("OLLAMA_BASE_URL", "http://localhost:11434")
    return ChatOllama(model=model, base_url=base_url, temperature=float(_env_or_secret("LLM_TEMPERATURE", "0")))

def get_llm(preferred_provider: str = None, mode: str = "prod"):
    """
    Retorna um LLM pronto para uso e o nome do provedor escolhido.
    - preferred_provider: "Groq" | "OpenAI" | "Ollama" ou None
    - mode: "test" (respeita preferred_provider/mostra selector) ou "prod" (autônomo)
    Em modo prod, tenta ordem Groq -> OpenAI -> Ollama.
    Em modo test, se preferred_provider for informado, tenta esse primeiro.
    """

    order_prod = ["Groq", "OpenAI", "Ollama"]
    # se estiver em modo test e passou preferred_provider, tenta apenas ele primeiro
    providers = []
    if mode == "test" and preferred_provider:
        providers.append(preferred_provider)
        for p in order_prod:
            if p != preferred_provider:
                providers.append(p)
    else:
        providers = order_prod

    last_exc = None
    for p in providers:
        try:
            if p == "Groq":
                llm = init_groq()
                return llm, "Groq"
            elif p == "OpenAI":
                llm = init_openai()
                return llm, "OpenAI"
            elif p == "Ollama":
                llm = init_ollama()
                return llm, "Ollama"
        except Exception as e:
            last_exc = e
            # registra e tenta próximo
            continue

    # Nenhum provedor funcionou
    raise RuntimeError("Falha ao inicializar qualquer LLM. Último erro: {}".format(last_exc))