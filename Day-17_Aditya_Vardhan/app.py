from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import requests
import streamlit as st

# CrewAI logging uses emoji; Windows consoles need UTF-8.
if sys.platform == "win32":
    os.environ.setdefault("PYTHONUTF8", "1")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except (OSError, ValueError, TypeError):
                pass

st.set_page_config(
    page_title="Day 17 Multi-Agent Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL_NAME = "llama3.2:3b"
MAX_HISTORY_MESSAGES = 6

SAMPLE_PROMPTS = [
    "Explain linear regression in simple terms.",
    "Write a SQL query to find top 5 customers by revenue.",
    "What Python libraries are best for time-series forecasting?",
]

AGENTS_CONFIG: Dict[str, Any] = {
    "supervisor_agent": {
        "role": "Supervisor",
        "goal": (
            "Decide which specialist agent should handle the user's request "
            "and coordinate the final answer."
        ),
        "backstory": (
            "You are an experienced manager who routes requests to the right "
            "specialist and combines their work into one useful response."
        ),
        "allow_delegation": True,
        "max_iter": 3,
        "verbose": True,
    },
    "data_scientist_agent": {
        "role": "Data Scientist",
        "goal": (
            "Solve machine learning, statistics, Python, AI, forecasting, and modeling problems."
        ),
        "backstory": (
            "You have deep experience in data science, machine learning, Python, statistics, and AI system design."
        ),
        "allow_delegation": False,
        "max_iter": 3,
        "verbose": True,
    },
    "data_analyst_agent": {
        "role": "Data Analyst",
        "goal": "Analyze data, perform EDA, write SQL, and produce concise reports.",
        "backstory": (
            "You specialize in dashboards, SQL, spreadsheets, reporting, and business insights."
        ),
        "allow_delegation": False,
        "max_iter": 3,
        "verbose": True,
    },
}

TASKS_CONFIG: Dict[str, Any] = {
    "analytics_manager_task": {
        "description": (
            "You are the Supervisor.\n\n"
            "Chat history:\n"
            "{chat_history}\n\n"
            "User request:\n"
            "{user_prompt}\n\n"
            "Route the request to the Data Scientist, the Data Analyst, or both.\n"
            "Use the Data Scientist for ML, statistics, Python, AI, forecasting, and modeling. "
            "Use the Data Analyst for SQL, dashboards, EDA, spreadsheets, and reporting.\n\n"
            "When delegating, use these exact coworker names:\n"
            "- data scientist\n"
            "- data analyst\n\n"
            "If both are needed, delegate to both and combine their answers into one clear final response."
        ),
        "expected_output": (
            "A concise final answer that directly solves the user's request, including any relevant explanation, steps, code examples, or data analysis output."
        ),
    }
}


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&display=swap');

        .stApp {
            background:
                radial-gradient(circle at 12% 18%, rgba(113, 168, 255, 0.20), transparent 24%),
                radial-gradient(circle at 88% 12%, rgba(85, 224, 180, 0.14), transparent 22%),
                radial-gradient(circle at 50% 92%, rgba(255, 193, 92, 0.08), transparent 22%),
                linear-gradient(180deg, #070b14 0%, #0b1120 44%, #090d17 100%);
            color: #ecf2ff;
            font-family: 'Space Grotesk', 'Segoe UI', sans-serif;
        }

        .block-container {
            padding-top: 1rem;
            padding-bottom: 2rem;
            max-width: 1180px;
        }

        [data-testid="stSidebar"] {
            background: rgba(8, 12, 22, 0.96);
            border-right: 1px solid rgba(255, 255, 255, 0.06);
        }

        [data-testid="stSidebar"] * {
            color: #e9eefb;
        }

        [data-testid="stSidebar"] .stMarkdown h1,
        [data-testid="stSidebar"] .stMarkdown h2,
        [data-testid="stSidebar"] .stMarkdown h3 {
            font-family: 'Space Grotesk', 'Segoe UI', sans-serif;
        }

        .hero {
            padding: 1.4rem 1.5rem 1.15rem;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 24px;
            background:
                linear-gradient(135deg, rgba(21, 28, 49, 0.96), rgba(11, 16, 30, 0.96)),
                radial-gradient(circle at top right, rgba(113, 168, 255, 0.18), transparent 26%);
            box-shadow: 0 24px 70px rgba(0, 0, 0, 0.28);
            margin-bottom: 1rem;
        }

        .hero h1 {
            margin: 0;
            font-size: 2.25rem;
            letter-spacing: -0.05em;
            line-height: 1.05;
        }

        .hero p {
            margin: 0.6rem 0 0;
            color: rgba(233, 238, 251, 0.74);
            line-height: 1.55;
            max-width: 64ch;
        }

        .hero-topline {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
            flex-wrap: wrap;
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: rgba(255, 255, 255, 0.86);
            font-size: 0.82rem;
            letter-spacing: 0.01em;
        }

        .hero-grid {
            display: flex;
            gap: 0.7rem;
            margin-top: 1rem;
            flex-wrap: wrap;
        }

        .hero-card {
            flex: 1 1 180px;
            padding: 0.9rem 1rem;
            border-radius: 18px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            background: rgba(255, 255, 255, 0.04);
            backdrop-filter: blur(10px);
        }

        .hero-card .label {
            color: rgba(233, 238, 251, 0.58);
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            margin-bottom: 0.28rem;
        }

        .hero-card .value {
            font-size: 0.96rem;
            color: #ffffff;
            line-height: 1.35;
        }

        .welcome-card {
            padding: 1.2rem 1.25rem;
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            background: linear-gradient(135deg, rgba(255, 255, 255, 0.045), rgba(255, 255, 255, 0.02));
            margin-bottom: 0.95rem;
        }

        .welcome-card h3 {
            margin: 0 0 0.35rem;
            font-size: 1.06rem;
        }

        .welcome-card p {
            margin: 0;
            color: rgba(233, 238, 251, 0.7);
            line-height: 1.5;
        }

        .prompt-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.8rem;
            margin-top: 0.9rem;
        }

        .prompt-card {
            border-radius: 18px;
            border: 1px solid rgba(255, 255, 255, 0.09);
            background: rgba(255, 255, 255, 0.035);
            padding: 0.95rem;
        }

        .prompt-card .kicker {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: rgba(233, 238, 251, 0.5);
            margin-bottom: 0.3rem;
        }

        .prompt-card .copy {
            color: #fff;
            line-height: 1.45;
            margin-bottom: 0.75rem;
            min-height: 3.2em;
        }

        .prompt-card button {
            width: 100%;
        }

        section[data-testid="stChatMessage"] {
            border-radius: 18px;
            border: 1px solid rgba(255, 255, 255, 0.06);
            background: rgba(255, 255, 255, 0.03);
            box-shadow: 0 14px 40px rgba(0, 0, 0, 0.16);
            padding: 0.2rem 0.15rem;
        }

        section[data-testid="stChatMessage"] div[data-testid="stMarkdownContainer"] p {
            line-height: 1.6;
            color: #eef3ff;
        }

        section[data-testid="stChatInput"] {
            padding: 0.7rem 0.85rem 0.85rem;
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.06), rgba(255, 255, 255, 0.03));
            box-shadow: 0 18px 50px rgba(0, 0, 0, 0.22);
        }

        div[data-testid="stChatInput"] textarea,
        section[data-testid="stChatInput"] textarea {
            border-radius: 16px !important;
            border: 1px solid rgba(255, 255, 255, 0.10) !important;
            background: rgba(12, 16, 32, 0.92) !important;
            color: #eef3ff !important;
            caret-color: #ffffff !important;
            font-size: 1rem;
        }

        div[data-testid="stChatInput"] textarea::placeholder,
        section[data-testid="stChatInput"] textarea::placeholder {
            color: rgba(233, 238, 251, 0.45) !important;
        }

        section[data-testid="stChatInput"] button {
            border-radius: 14px !important;
            background: rgba(113, 168, 255, 0.18) !important;
            border: 1px solid rgba(113, 168, 255, 0.24) !important;
            color: #ffffff !important;
        }

        section[data-testid="stChatInput"] button:hover {
            background: rgba(113, 168, 255, 0.26) !important;
        }

        div[data-testid="stExpander"] details {
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            background: rgba(255, 255, 255, 0.025);
        }

        div[data-testid="stButton"] button {
            border-radius: 14px !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            background: rgba(255, 255, 255, 0.04) !important;
            color: #ffffff !important;
        }

        div[data-testid="stButton"] button:hover {
            border-color: rgba(113, 168, 255, 0.5) !important;
            background: rgba(113, 168, 255, 0.14) !important;
        }

        .sidebar-chip {
            display: block;
            padding: 0.8rem 0.9rem;
            margin-bottom: 0.8rem;
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            background: rgba(255, 255, 255, 0.04);
        }

        .sidebar-chip strong {
            display: block;
            margin-bottom: 0.25rem;
        }

        .sidebar-chip span {
            color: rgba(233, 238, 251, 0.7);
            font-size: 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    defaults = {
        "messages": [],
        "ollama_base_url": DEFAULT_OLLAMA_BASE_URL,
        "selected_model": DEFAULT_MODEL_NAME,
        "temperature": 0.2,
        "pending_prompt": None,
        "enable_supervisor": True,
        "enable_data_scientist": True,
        "enable_data_analyst": True,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_data(show_spinner=False)
def load_configs() -> tuple[Dict[str, Any], Dict[str, Any]]:
    return AGENTS_CONFIG, TASKS_CONFIG


@st.cache_data(show_spinner=False, ttl=30)
def get_ollama_models(base_url: str) -> List[str]:
    try:
        response = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=5)
        response.raise_for_status()
        payload = response.json()
        models = [item.get("name") for item in payload.get("models", [])]
        return [model for model in models if model]
    except Exception:
        return []


def build_llm(model: str, base_url: str, temperature: float):
    from crewai import LLM

    return LLM(
        model=f"ollama/{model}",
        base_url=base_url,
        temperature=temperature,
    )


def build_agent(cfg: Dict[str, Any], llm: Any, fast_mode: bool):
    from crewai import Agent

    configured_max_iter = int(cfg.get("max_iter", 2))
    max_iter = min(configured_max_iter, 2) if fast_mode else configured_max_iter

    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=cfg["backstory"],
        llm=llm,
        verbose=bool(cfg.get("verbose", True)),
        allow_delegation=bool(cfg.get("allow_delegation", False)),
        max_iter=max_iter,
    )


def build_chat_history(messages: List[Dict[str, Any]], max_messages: int) -> str:
    recent_messages = messages[-max_messages:]
    lines: List[str] = []

    for message in recent_messages:
        role = message.get("role", "unknown").upper()
        agent_name = message.get("agent_name", "")
        content = message.get("content", "")
        if role == "ASSISTANT" and agent_name:
            lines.append(f"{role} ({agent_name}): {content}")
        else:
            lines.append(f"{role}: {content}")

    return "\n".join(lines)


def pick_enabled_agent_key(user_prompt: str, enabled_agent_keys: List[str]) -> str:
    if len(enabled_agent_keys) == 1:
        return enabled_agent_keys[0]

    return enabled_agent_keys[0]

def pick_agent_key_for_prompt(user_prompt: str, enabled_agent_keys: List[str]) -> str:
    prompt = user_prompt.lower()
    analyst_keywords = (
        "sql",
        "query",
        "dashboard",
        "report",
        "analysis",
        "eda",
        "spreadsheet",
        "revenue",
        "table",
        "customer",
    )
    if "data_analyst_agent" in enabled_agent_keys and any(
        keyword in prompt for keyword in analyst_keywords
    ):
        return "data_analyst_agent"
    return pick_enabled_agent_key(user_prompt, enabled_agent_keys)


def build_manager_task(
    tasks_config: Dict[str, Any],
    chat_history: str,
    user_prompt: str,
):
    from crewai import Task

    cfg = tasks_config["analytics_manager_task"]
    return Task(
        description=cfg["description"].format(
            chat_history=chat_history or "(no prior messages)",
            user_prompt=user_prompt,
        ),
        expected_output=cfg["expected_output"],
    )


def build_direct_task(agent: Any, user_prompt: str, chat_history: str):
    from crewai import Task

    return Task(
        agent=agent,
        description=(
            "Answer the user directly and concisely.\n\n"
            f"Chat history:\n{chat_history or '(no prior messages)'}\n\n"
            f"User request:\n{user_prompt}"
        ),
        expected_output="A direct, concise answer with only the useful result.",
    )


def extract_result_text(result: Any) -> str:
    if result is None:
        return ""

    if isinstance(result, str):
        return clean_response_text(result)

    for attr in ("raw", "final_output", "output"):
        value = getattr(result, attr, None)
        if value:
            return clean_response_text(str(value))

    tasks_output = getattr(result, "tasks_output", None)
    if tasks_output:
        last_task = tasks_output[-1]
        for attr in ("raw", "output", "summary", "description"):
            value = getattr(last_task, attr, None)
            if value:
                return clean_response_text(str(value))

    return clean_response_text(str(result))


def clean_response_text(text: str) -> str:
    cleaned_lines: List[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue

        lowered = stripped.lower()
        if stripped.startswith("{") and stripped.endswith("}"):
            continue
        if "delegate_work_to_coworker" in lowered:
            continue
        if lowered.startswith('{"name":'):
            continue
        if lowered.startswith("tool calls:"):
            continue
        if lowered.startswith("tool call:"):
            continue
        if "coworker mentioned not found" in lowered:
            continue

        cleaned_lines.append(line)

    cleaned_text = "\n".join(cleaned_lines)
    cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text).strip()
    return cleaned_text


def run_crew(
    user_prompt: str,
    chat_history: str,
    model: str,
    base_url: str,
    temperature: float,
    enable_supervisor: bool,
    enable_data_scientist: bool,
    enable_data_analyst: bool,
) -> str:
    from crewai import Crew, Process

    agents_config, tasks_config = load_configs()
    llm = build_llm(model=model, base_url=base_url, temperature=temperature)

    enabled_agent_keys: List[str] = []
    if enable_data_scientist:
        enabled_agent_keys.append("data_scientist_agent")
    if enable_data_analyst:
        enabled_agent_keys.append("data_analyst_agent")

    if not enabled_agent_keys:
        raise ValueError("Enable at least one specialist agent to answer prompts.")

    use_direct_path = len(enabled_agent_keys) == 1 or not enable_supervisor

    if use_direct_path:
        agent_key = pick_agent_key_for_prompt(user_prompt, enabled_agent_keys)
        agent = build_agent(agents_config[agent_key], llm, False)
        task = build_direct_task(agent, user_prompt, chat_history)
        crew = Crew(
            agents=[agent],
            tasks=[task],
            process=Process.sequential,
            verbose=False,
            memory=False,
        )
        result = crew.kickoff()
        return extract_result_text(result)

    supervisor = build_agent(agents_config["supervisor_agent"], llm, False)
    scientist = build_agent(agents_config["data_scientist_agent"], llm, False)
    analyst = build_agent(agents_config["data_analyst_agent"], llm, False)
    manager_task = build_manager_task(tasks_config, chat_history, user_prompt)

    crew = Crew(
        agents=[scientist, analyst],
        tasks=[manager_task],
        manager_agent=supervisor,
        manager_llm=llm,
        process=Process.hierarchical,
        verbose=False,
        memory=False,
    )

    result = crew.kickoff()
    return extract_result_text(result)


def build_error_message(error: Exception, model: str) -> str:
    return f"""**CrewAI could not complete the request.**

```
{error}
```

**Quick checks**

1. Start Ollama: `ollama serve`
2. Confirm the model: `ollama list`
3. Pull the model if needed: `ollama pull {model}`
4. Run this app with **Python 3.12** (CrewAI is not compatible with Python 3.14+).
"""


def render_sidebar(agents_config: Dict[str, Any]):
    with st.sidebar:
        st.markdown("## Controls")
        st.markdown(
            """
            <div class="sidebar-chip">
                <strong>Agent routing</strong>
                <span>Turn agents on or off to change how prompts are handled.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Agent Switches")
        st.session_state.enable_supervisor = st.toggle(
            "Supervisor",
            value=bool(st.session_state.enable_supervisor),
            help="Use the hierarchical crew when enabled.",
        )
        st.session_state.enable_data_scientist = st.toggle(
            "Data Scientist",
            value=bool(st.session_state.enable_data_scientist),
            help="Enable ML, Python, statistics, and forecasting replies.",
        )
        st.session_state.enable_data_analyst = st.toggle(
            "Data Analyst",
            value=bool(st.session_state.enable_data_analyst),
            help="Enable SQL, dashboards, reporting, and analysis replies.",
        )

        st.session_state.ollama_base_url = st.text_input(
            "Ollama URL",
            value=st.session_state.ollama_base_url,
            placeholder="http://localhost:11434",
        )

        available_models = get_ollama_models(st.session_state.ollama_base_url)
        ollama_connected = bool(available_models)

        if ollama_connected:
            model_options = available_models
            if st.session_state.selected_model not in model_options:
                st.session_state.selected_model = (
                    DEFAULT_MODEL_NAME
                    if DEFAULT_MODEL_NAME in model_options
                    else model_options[0]
                )
            st.session_state.selected_model = st.selectbox(
                "Model",
                options=model_options,
                index=model_options.index(st.session_state.selected_model),
            )
        else:
            st.session_state.selected_model = st.text_input(
                "Model",
                value=st.session_state.selected_model,
                help="Enter a model name from `ollama list`.",
            )

        st.session_state.temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state.temperature),
            step=0.1,
        )

        st.divider()
        with st.expander("Agents", expanded=False):
            for key, cfg in agents_config.items():
                st.markdown(f"**{cfg.get('role', key)}**")
                st.caption(cfg.get("goal", ""))
                st.write(
                    f"Delegation: {'enabled' if cfg.get('allow_delegation') else 'disabled'}"
                )
                st.divider()

        st.divider()
        if st.button("Clear chat", use_container_width=True, type="secondary"):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.rerun()

        return ollama_connected


def render_hero(
    ollama_base_url: str,
    selected_model: str,
    ollama_connected: bool,
    enable_supervisor: bool,
    enable_data_scientist: bool,
    enable_data_analyst: bool,
) -> None:
    connection_class = "ok" if ollama_connected else "warn"
    connection_label = "Connected" if ollama_connected else "Not detected"
    if enable_supervisor and enable_data_scientist and enable_data_analyst:
        mode_label = "Full crew"
        mode_subtitle = "Supervisor routes between both specialist agents"
    elif enable_data_scientist and enable_data_analyst:
        mode_label = "Direct crew"
        mode_subtitle = "Two specialists available without supervisor routing"
    elif enable_data_scientist or enable_data_analyst:
        mode_label = "Single agent"
        mode_subtitle = "Only one specialist is enabled"
    else:
        mode_label = "No agents"
        mode_subtitle = "Enable at least one specialist agent"

    active_agents: List[str] = []
    if enable_supervisor:
        active_agents.append("Supervisor")
    if enable_data_scientist:
        active_agents.append("Data Scientist")
    if enable_data_analyst:
        active_agents.append("Data Analyst")
    active_agents_label = ", ".join(active_agents) if active_agents else "None"

    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-topline">
                <div>
                    <div class="hero-badge">Day 17 · CrewAI workspace</div>
                    <h1>Multi-Agent Assistant</h1>
                    <p>
                        A focused Ollama chat app with simple agent switching and a minimal main view.
                    </p>
                </div>
                <div class="hero-badge">{mode_label} · {mode_subtitle}</div>
            </div>
            <div class="hero-grid">
                <div class="hero-card">
                    <div class="label">Connection</div>
                    <div class="value">Ollama: {connection_label}</div>
                </div>
                <div class="hero-card">
                    <div class="label">Model</div>
                    <div class="value">{selected_model}</div>
                </div>
                <div class="hero-card">
                    <div class="label">Active agents</div>
                    <div class="value">{active_agents_label}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome() -> None:
    st.markdown(
        """
        <div class="welcome-card">
            <h3>Start a conversation</h3>
            <p>
                Ask about machine learning, statistics, Python, SQL, dashboards,
                or reporting. The supervisor will delegate to the right agent.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="prompt-grid">', unsafe_allow_html=True)
    prompt_labels = [
        ("Quick explain", SAMPLE_PROMPTS[0]),
        ("SQL help", SAMPLE_PROMPTS[1]),
        ("Python ideas", SAMPLE_PROMPTS[2]),
    ]
    cols = st.columns(3)
    for index, (kicker, prompt) in enumerate(prompt_labels):
        with cols[index]:
            st.markdown(
                f"""
                <div class="prompt-card">
                    <div class="kicker">{kicker}</div>
                    <div class="copy">{prompt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Use prompt", key=f"sample_{index}", use_container_width=True):
                st.session_state.pending_prompt = prompt
                st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def render_chat_history(messages: List[Dict[str, Any]]) -> None:
    for message in messages:
        role = message.get("role")
        content = message.get("content", "")
        agent_name = message.get("agent_name", "")
        is_error = message.get("is_error", False)

        if role == "user":
            with st.chat_message("user"):
                st.markdown(content)
        elif role == "assistant":
            with st.chat_message("assistant", avatar="🤖"):
                if agent_name:
                    st.markdown(f"**{agent_name}**")
                if is_error:
                    st.error(content)
                else:
                    st.markdown(content)


def process_user_prompt(user_prompt: str, max_history_messages: int) -> None:
    with st.chat_message("user"):
        st.markdown(user_prompt)

    st.session_state.messages.append({"role": "user", "content": user_prompt})

    chat_history = build_chat_history(
        st.session_state.messages[:-1],
        max_history_messages,
    )

    with st.chat_message("assistant", avatar="🤖"):
        st.markdown("**Supervisor Agent**")
        status = st.status("Routing to the crew...", expanded=False)
        status.write("Supervisor is choosing the right specialist.")
        try:
            response = run_crew(
                user_prompt=user_prompt,
                chat_history=chat_history,
                model=st.session_state.selected_model,
                base_url=st.session_state.ollama_base_url,
                temperature=st.session_state.temperature,
                enable_supervisor=st.session_state.enable_supervisor,
                enable_data_scientist=st.session_state.enable_data_scientist,
                enable_data_analyst=st.session_state.enable_data_analyst,
            )

            if not response.strip():
                response = "CrewAI finished, but no response text was returned."

            status.update(label="Done", state="complete", expanded=False)
            st.markdown(response)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "agent_name": "Supervisor Agent",
                    "content": response,
                }
            )
        except Exception as error:
            friendly_error = build_error_message(error, st.session_state.selected_model)
            status.update(label="Request failed", state="error", expanded=True)
            st.markdown(friendly_error)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "agent_name": "System",
                    "content": friendly_error,
                    "is_error": True,
                }
            )


def main() -> None:
    inject_styles()
    init_session_state()

    try:
        agents_config, _ = load_configs()
    except Exception as config_error:
        st.error(f"Config loading failed: {config_error}")
        st.stop()

    ollama_connected = render_sidebar(agents_config)

    max_history_messages = MAX_HISTORY_MESSAGES

    st.markdown(
        """
        <div style="margin-bottom: 0.75rem; color: rgba(233,238,251,0.68); font-size: 0.92rem;">
            Ask a question or pick a prompt chip. The app will route it through the enabled agents.
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_hero(
        st.session_state.ollama_base_url,
        st.session_state.selected_model,
        ollama_connected,
        st.session_state.enable_supervisor,
        st.session_state.enable_data_scientist,
        st.session_state.enable_data_analyst,
    )

    user_prompt = st.session_state.pop("pending_prompt", None)
    if user_prompt is None:
        user_prompt = st.chat_input("Ask the crew a question...")

    if not st.session_state.messages and not user_prompt:
        render_welcome()

    render_chat_history(st.session_state.messages)

    if not user_prompt:
        return

    process_user_prompt(user_prompt, max_history_messages)


if __name__ == "__main__":
    main()
