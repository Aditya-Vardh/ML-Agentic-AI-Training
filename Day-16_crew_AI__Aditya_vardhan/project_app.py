import time
import requests
import streamlit as st
from crewai import Agent, Crew, Process, Task, LLM

st.set_page_config(page_title="CrewAI Data Scientist", page_icon="🤖", layout="centered")

# Cool Student-Friendly CSS with Gradient
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0F172A 0%, #1E2937 100%);
    }
    .main .block-container {
        padding-top: 2rem;
        max-width: 920px;
    }
    h1 {
        background: linear-gradient(90deg, #22D3EE, #A78BFA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        font-weight: bold;
    }
    .stChatMessage {
        border-radius: 18px;
        padding: 14px 18px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    .stMetric {
        background-color: #1E2937;
        border-radius: 12px;
        border: 1px solid #334155;
    }
    button {
        border-radius: 10px;
        font-weight: 500;
    }
    .sidebar .stSuccess {
        background-color: #166534;
        color: #86EFAC;
    }
</style>
""", unsafe_allow_html=True)

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"

if "messages" not in st.session_state:
    st.session_state.messages = []
if "total_input_tokens" not in st.session_state:
    st.session_state.total_input_tokens = 0
if "total_output_tokens" not in st.session_state:
    st.session_state.total_output_tokens = 0

def get_ollama_models(base_url):
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=5)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []

with st.sidebar:
    st.title("🤖 CrewAI")
    st.caption("My Data Science Buddy")
    
    st.divider()
    st.subheader("🔌 Ollama Connection")
    ollama_base_url = st.text_input("Base URL", DEFAULT_OLLAMA_BASE_URL)
    
    models = get_ollama_models(ollama_base_url)
    if models:
        st.success("✅ Ollama Connected")
    else:
        st.error("❌ Ollama Not Connected")

    selected_model = st.selectbox(
        "Model", 
        models if models else [DEFAULT_OLLAMA_MODEL],
        index=0
    )

    st.divider()
    st.subheader("📊 Chat Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Messages", len(st.session_state.messages))
        st.metric("Input Tokens", st.session_state.total_input_tokens)
    with col2:
        st.metric("Output Tokens", st.session_state.total_output_tokens)

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_input_tokens = 0
        st.session_state.total_output_tokens = 0
        st.rerun()

def build_llm():
    return LLM(
        model=f"ollama/{selected_model}",
        base_url=ollama_base_url,
        temperature=0.3
    )

def build_agent():
    return Agent(
        role="Senior Data Scientist",
        goal="Help students understand data science concepts",
        backstory="A friendly AI tutor who explains things clearly.",
        llm=build_llm(),
        verbose=False,
        allow_delegation=False,
        respect_context_window=True,
        use_system_prompt=True,
    )

def run_agent(prompt, history):
    context = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history)
    agent = build_agent()

    task = Task(
        description=f"""
Previous Conversation:
{context}

Current User Message:
{prompt}

Answer naturally and helpfully.
""",
        expected_output="Helpful conversational answer.",
        agent=agent
    )

    try:
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        start = time.time()
        result = crew.kickoff()
        elapsed = round(time.time() - start, 2)

        metrics = {
            "input_tokens": len(context.split()),
            "output_tokens": len(str(result).split()),
            "time": elapsed
        }
        return str(result), metrics
    except Exception as e:
        return f"❌ Oops! Something went wrong: {str(e)}\nMake sure Ollama is running.", {"input_tokens": 0, "output_tokens": 0, "time": 0}

# Main Area
st.title("🤖 CrewAI Data Scientist")
st.caption("💡 My Cool AI Data Science Helper")

if len(st.session_state.messages) == 0:
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown("Hey there! 👋 I'm your AI Data Science buddy. Ask me anything — from Python tips to ML concepts!")

for m in st.session_state.messages:
    if m["role"] == "user":
        with st.chat_message("user", avatar="👤"):
            st.markdown(m["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(m["content"])

prompt = st.chat_input("Ask me anything about data science...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking..."):
            answer, metrics = run_agent(prompt, st.session_state.messages[:-1])
            st.markdown(answer)
            
            with st.expander("📈 Response Stats"):
                c1, c2, c3 = st.columns(3)
                c1.metric("Input", metrics["input_tokens"])
                c2.metric("Output", metrics["output_tokens"])
                c3.metric("Time", f"{metrics['time']}s")

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.total_input_tokens += metrics["input_tokens"]
    st.session_state.total_output_tokens += metrics["output_tokens"]
    st.rerun()