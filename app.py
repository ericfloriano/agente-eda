# app.py
import os
import io
import re
import ast
import astor
import time
import traceback

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from llm_manager import get_llm

# LangChain imports
from langchain.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import SQLiteChatMessageHistory

# --- Config ---
st.set_page_config(page_title="Agente EDA (Groq primary)", layout="wide")
MODE = os.environ.get("MODE") or (st.secrets.get("MODE") if hasattr(st, "secrets") else "prod")
# Garantir string
MODE = MODE.lower() if isinstance(MODE, str) else "prod"

# --- Utilitários de CSV e colnames ---
def load_robust_csv(uploaded_file):
    bytes_data = uploaded_file.getvalue()
    try:
        s = bytes_data.decode("utf-8")
    except UnicodeDecodeError:
        s = bytes_data.decode("latin-1")
    return pd.read_csv(io.StringIO(s), sep=None, engine="python")

def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    new_columns = []
    for c in df.columns:
        try:
            val = ast.literal_eval(str(c))
            if isinstance(val, tuple) and len(val) > 1:
                name = str(val[1])
            else:
                name = str(c)
        except Exception:
            name = str(c)
        name = name.strip().lower().replace(" ", "_")
        name = re.sub(r'[^\w_]', '', name)
        new_columns.append(name)
    df.columns = new_columns
    return df

# --- Ferramenta de execução segura (sandbox leve) ---
@tool
def execute_python(code: str, plot_title: str = "Gráfico"):
    """
    Executa código Python com proteção mínima.
    - `df` está disponível no escopo.
    - Para tabelas / texto: usar print(...)
    - Para gráficos Plotly: retornar uma variável do tipo plotly.graph_objs.Figure
      ou construir com plotly.express (px) e deixá-la no escopo.
    Retorna mensagem de sucesso ou erro.
    """
    # Checagens AST: proíbe imports e chamadas sensíveis
    try:
        parsed = ast.parse(code)
    except Exception as e:
        return f"Erro ao analisar código: {e}"

    forbidden_calls = {"exec", "eval", "compile", "__import__", "open"}
    forbidden_modules = {"os", "subprocess", "shutil", "pathlib", "socket", "multiprocessing", "ctypes"}

    for node in ast.walk(parsed):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return "🚫 Importações não permitidas no código executado."
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in forbidden_calls:
                return f"🚫 Uso de função proibida no código: {func.id}"
            if isinstance(func, ast.Attribute):
                if isinstance(func.value, ast.Name) and func.value.id in forbidden_modules:
                    return f"🚫 Acesso a módulo proibido: {func.value.id}"
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in forbidden_modules:
                return f"🚫 Acesso a módulo proibido: {node.value.id}"

    # Execução em ambiente restrito
    safe_builtins = {
        "len": len, "range": range, "min": min, "max": max, "sum": sum,
        "print": print, "sorted": sorted, "abs": abs, "round": round
    }
    exec_globals = {
        "__builtins__": safe_builtins,
        "df": st.session_state.df,
        "pd": pd,
        "px": px,
        "go": go
    }
    exec_locals = {}

    try:
        buf = io.StringIO()
        # captura saída de print
        import sys
        old_stdout = sys.stdout
        sys.stdout = buf
        exec(compile(parsed, filename="<user_code>", mode="exec"), exec_globals, exec_locals)
        sys.stdout = old_stdout
        text_output = buf.getvalue()
    except Exception as e:
        sys.stdout = old_stdout
        tb = traceback.format_exc()
        return f"Erro ao executar código: {e}\n\n{tb}"

    # Detecta figuras Plotly no escopo das variáveis locais/ globais
    figs = []
    for v in list(exec_locals.values()) + list(exec_globals.values()):
        # checa nomes de classes compatíveis com plotly
        try:
            if isinstance(v, go.Figure):
                figs.append(v)
        except Exception:
            pass

    if figs:
        for fig in figs:
            st.session_state.generated_plots.append({"title": plot_title, "figure": fig})
        return f"✅ Gráfico '{plot_title}' gerado e adicionado ao Dashboard."
    else:
        # sem figuras, retorna saída textual
        out_preview = text_output.strip()[:2000]
        return f"✅ Código executado com sucesso.\n\nSaída:\n```\n{out_preview}\n```"

# --- Prompt de sistema (agente) ---
SYSTEM_PROMPT = """
Você é um agente especialista em análise exploratória de dados (EDA).
O DataFrame `df` já está carregado e as bibliotecas pandas (pd) e plotly (px, go) estão disponíveis.
Regras:
- Sempre produza código que será executado com a ferramenta `execute_python`.
- Para tabelas/texto use print(...). Para gráficos use plotly (px / go) e guarde a figura em uma variável.
- Responda sempre em Português do Brasil.
- Não utilize plt.show(), plt.savefig(), exec(), eval() ou importações no código enviado.
"""

# --- Sessão / estado ---
st.session_state.setdefault("generated_plots", [])
DB_PATH = "data/chat_history.db"
st.session_state.setdefault("history", SQLiteChatMessageHistory(session_id="eda_agent", database_path=DB_PATH))

# --- UI lateral e upload ---
with st.sidebar:
    st.header("1) Upload de CSV")
    uploaded_files = st.file_uploader("Escolha um ou mais CSVs", type="csv", accept_multiple_files=True)
    st.markdown("---")
    st.header("2) Modo / Testes")
    st.markdown(f"Modo atual: **{MODE}** (defina MODE=prod ou MODE=test)")
    # Se estamos em modo de teste, mostra seletor de provider (apenas para testes)
    selected_provider = None
    if MODE == "test":
        selected_provider = st.selectbox("Selecionar provedor (teste)", ["Groq", "OpenAI", "Ollama"], index=0)

    st.markdown("---")
    if st.button("Limpar sessão (estado)"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.experimental_rerun()

    st.markdown("### Exemplos rápidos")
    st.markdown("- `Mostre um resumo estatístico dos dados.`\n- `Crie um histograma da coluna idade`")

# --- Inicialização do agente após upload ---
if uploaded_files and "agent_initialized" not in st.session_state:
    with st.spinner("Processando CSV(s) e inicializando agente..."):
        try:
            dfs = [load_robust_csv(f) for f in uploaded_files]
            df = pd.concat(dfs, ignore_index=True)
            df = clean_column_names(df)
            st.session_state.df = df

            # Inicializa LLM via llm_manager: tenta provider preferido (modo test) ou ordem automática
            llm, provider_name = get_llm(preferred_provider=selected_provider, mode=MODE)
            st.session_state.llm_provider = provider_name

            # Monta prompt template e agente
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", SYSTEM_PROMPT),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ])

            tools = [execute_python]
            agent = create_tool_calling_agent(llm, tools, prompt_template)
            agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

            st.session_state.agent_with_history = RunnableWithMessageHistory(
                agent_executor,
                lambda session_id: st.session_state.history,
                input_messages_key="input",
                history_messages_key="chat_history",
                agent_scratchpad_messages_key="agent_scratchpad"
            )

            st.session_state.agent_initialized = True
            st.success(f"Agente inicializado (provedor: {provider_name}) ✅")
        except Exception as e:
            st.error(f"Falha ao iniciar agente: {e}")
            st.exception(e)

# --- Função de fallback em runtime (quando uma invocação falhar) ---
def try_fallback_and_retry(prompt, current_provider):
    providers_order = ["Groq", "OpenAI", "Ollama"]
    # tenta todos exceto o atual, em ordem
    for p in providers_order:
        if p == current_provider:
            continue
        try:
            llm, prov_name = get_llm(preferred_provider=p, mode=MODE)
            # rebuild agent
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", SYSTEM_PROMPT),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ])
            tools = [execute_python]
            agent = create_tool_calling_agent(llm, tools, prompt_template)
            agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

            st.session_state.agent_with_history = RunnableWithMessageHistory(
                agent_executor,
                lambda session_id: st.session_state.history,
                input_messages_key="input",
                history_messages_key="chat_history",
                agent_scratchpad_messages_key="agent_scratchpad"
            )
            st.session_state.llm_provider = prov_name
            # tenta invocar de novo
            response = st.session_state.agent_with_history.invoke(
                {"input": prompt},
                {"configurable": {"session_id": "eda_agent"}}
            )
            return response, prov_name
        except Exception:
            continue
    raise RuntimeError("Todos os provedores falharam ao tentar fallback.")

# --- Interface principal ---
st.title("🤖 Agente EDA — Groq (fallback automático)")

if "df" in st.session_state:
    tab1, tab2 = st.tabs(["💬 Chat", "📊 Dashboard"])
    with tab1:
        st.markdown("#### Pré-visualização")
        st.dataframe(st.session_state.df.head(10))
        st.divider()

        # exibe histórico já persistido
        for msg in st.session_state.history.messages:
            with st.chat_message(msg.type):
                st.markdown(msg.content)

        if prompt := st.chat_input("Pergunte algo sobre o dataset..."):
            with st.chat_message("human"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("O agente está pensando..."):
                    try:
                        response = st.session_state.agent_with_history.invoke(
                            {"input": prompt},
                            {"configurable": {"session_id": "eda_agent"}}
                        )
                        st.markdown(response["output"])
                    except Exception as e:
                        # tenta fallback e re-executa
                        st.warning(f"Ocorreu um erro com o provedor atual ({st.session_state.get('llm_provider')}), tentando fallback...")
                        try:
                            response, new_provider = try_fallback_and_retry(prompt, st.session_state.get("llm_provider"))
                            st.success(f"Fallback realizado para: {new_provider}")
                            st.markdown(response["output"])
                        except Exception as e2:
                            st.error(f"Falha após tentativas de fallback: {e2}")
    with tab2:
        st.write("### Gráficos gerados")
        if not st.session_state.generated_plots:
            st.info("Peça ao agente para criar um gráfico (via chat).")
        else:
            for p in reversed(st.session_state.generated_plots):
                st.subheader(p["title"])
                st.plotly_chart(p["figure"], use_container_width=True)
                st.divider()
else:
    st.info("Faça upload de um CSV na barra lateral para começar.")