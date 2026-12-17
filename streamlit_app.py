
import os
import re
import html
import uuid
import base64

from pathlib import Path

import httpx
import streamlit as st


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EduNex",
    page_icon=str(Path(__file__).resolve().parent / "frontend/assets/logo.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

API_URL = os.getenv(
    "CURRICULUM_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

# Bundled stylesheet: prevents stale external CSS from overriding this release.
EDUNEX_CSS = ':root{--black:#030407;--blue:#1558C9;--lime:#D4FF24;--surface:#10141C;--border:#252C38;--muted:#A0A8B8;--white:#F1F5F9}\n.stApp{background:#030407;color:var(--white)}\n[data-testid="stHeader"]{background:transparent}\n[data-testid="stToolbar"]{visibility:hidden}\n[data-testid="stSidebar"]{background:#0A0D13;border-right:1px solid var(--border)}\n.block-container{max-width:1050px;padding-top:2rem;padding-bottom:2rem}\n.brand{display:flex;align-items:center;gap:10px;padding:8px 0 12px}.brand-logo{width:46px;height:46px;flex-shrink:0}.brand-logo img{width:100%;display:block}.brand-name{font-size:25px;font-weight:800;letter-spacing:-1px;color:var(--white)}.brand-name span{color:var(--lime)}.brand-subtitle{font-size:11px;color:var(--muted)}\n.section-label{color:var(--muted);font-size:10px;font-weight:700;letter-spacing:1.8px;margin:10px 0 4px}\n[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.55rem}\n.topbar{display:flex;justify-content:space-between;align-items:center;gap:12px;border-bottom:1px solid var(--border);padding-bottom:16px}.topbar-title{font-size:17px;font-weight:700;color:var(--white)}.topbar-subtitle{font-size:12px;color:var(--muted)}.status-online,.status-offline{font-size:12px;font-weight:600}.status-online{color:var(--lime)}.status-offline{color:#ff9292}\n.hero{display:grid;grid-template-columns:minmax(0,1fr) minmax(120px,32%);align-items:center;gap:24px;padding:25px 0 28px;border-bottom:1px solid var(--border)}.hero-art img{width:100%;max-width:260px;display:block;margin:auto}.eyebrow{font-size:11px;font-weight:750;color:var(--lime);letter-spacing:.4px}.hero h1{font-size:clamp(26px,3vw,39px);font-weight:800;line-height:1.5;letter-spacing:-1px;margin:8px 0;color:var(--white)}.hero h1 span{color:var(--lime)}.hero p{font-size:14px;line-height:1.65;color:var(--muted);margin:0;max-width:580px}\n.stButton>button{background:#101827;border:1px solid #30466b;color:var(--white);border-radius:12px;min-height:42px;transition:background .18s,border-color .18s}.stButton>button:hover{background:#132747;border-color:var(--lime);color:var(--white)}.stButton>button[kind="primary"]{background:var(--lime);color:var(--black);border-color:var(--lime);font-weight:700}.stButton>button[kind="primary"]:hover{background:#e3ff70;color:var(--black)}\n.st-key-subject_cards .stButton>button{min-height:106px;justify-content:flex-start;text-align:left;padding:12px 16px;background:#101827;border:1px solid #30466b}.st-key-subject_cards .stButton>button:hover{background:#142745;border-color:var(--lime)}.st-key-subject_cards .stButton>button [data-testid="stMarkdownContainer"]{width:100%;text-align:left}.st-key-subject_cards .stButton>button p{font-size:14px;line-height:1.45;margin:0;color:var(--muted)}.st-key-subject_cards .stButton>button p:first-child{font-weight:700;color:var(--white);font-size:16px}.st-key-subject_cards .stButton>button [data-testid="stIconMaterial"]{color:var(--lime)}\n[data-testid="stRadio"] label{padding:2px 0}[data-testid="stSelectbox"] [data-baseweb="select"]>div{background:#10141C;border-color:#303A4C;border-radius:10px}\n[data-testid="stChatMessage"]{background:#0D1119;border:1px solid #202A3B;border-radius:15px;padding:16px;margin:8px 0}[data-testid="stChatMessage"] p{line-height:1.85;font-size:15px}\n[data-testid="stChatInput"]{background:#10141C;border:1px solid #285CB4;border-radius:13px}[data-testid="stChatInput"] textarea{color:var(--white);background:transparent}[data-testid="stChatInput"] button{background:var(--lime);color:var(--black);border-radius:9px}[data-testid="stChatInput"] button:disabled{opacity:.45}[data-testid="stBottom"]{background:#030407}\n[data-testid="stExpander"]{border:1px solid #253650;border-radius:12px}[data-testid="stMetric"]{background:#101722;border:1px solid #263956;border-radius:12px;padding:14px}[data-testid="stMetricValue"]{color:var(--lime);font-size:23px}\n.source-card{border:1px solid #263956;border-left:3px solid var(--blue);border-radius:10px;background:#0D1420;padding:14px;margin:10px 0;overflow-wrap:anywhere}.source-id{color:var(--lime);font-size:11px;font-weight:700;letter-spacing:1px}.source-title{color:var(--white);font-weight:650;font-size:14px;margin:7px 0}.source-meta{color:#A8B7CD;font-size:12px;line-height:1.8}.source-file{color:var(--muted);font-size:10px;margin-top:8px}.footer-note{text-align:center;color:var(--muted);font-size:12px;padding:8px 0}\n@media(max-width:640px){.block-container{padding:1.5rem 1rem 2rem}.hero{grid-template-columns:1fr;gap:12px;padding:18px 0}.hero-art img{max-width:145px}.hero h1{font-size:28px}.st-key-subject_cards .stButton>button{min-height:90px}}\n@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}\n\n/* Explicit image and layout constraints */\n.brand-logo{width:46px!important;height:46px!important;overflow:hidden!important;background:transparent!important;flex:0 0 46px!important}\n.brand-logo img{width:46px!important;height:46px!important;max-width:46px!important;object-fit:contain!important}\n.hero{display:grid!important;grid-template-columns:minmax(0,1fr) minmax(100px,30%)!important;text-align:left!important;align-items:center!important;padding:18px 0!important;gap:18px!important}\n.hero-copy{min-width:0;text-align:left!important}.hero h1{font-size:clamp(25px,3vw,38px)!important;line-height:1.35!important;margin:8px 0!important}.hero p{margin:0!important;line-height:1.55!important}\n.hero-art{width:100%!important;max-width:230px!important;margin:0 auto!important}.hero-art img{width:100%!important;height:auto!important;max-width:230px!important;display:block!important}\n[data-testid="stAppDeployButton"],.stDeployButton{display:none!important}\n[data-testid="stMainBlockContainer"]{padding-top:1.5rem!important;padding-bottom:2rem!important}\n@media(max-width:640px){.hero{grid-template-columns:1fr!important}.hero-art{max-width:140px!important}}\n'
st.html("<style>" + EDUNEX_CSS + "</style>")


# ==========================================
# CONSTANTS
# ==========================================

SUBJECTS = {
    "All subjects": None,
    "English": "english",
    "Tamil": "tamil",
    "Mathematics": "mathematics",
}

LANGUAGES = {
    "Auto detect": "auto",
    "English": "english",
    "தமிழ்": "tamil",
    "Tanglish": "tanglish",
}

EXAMPLES = [
    {
        "label": "English · His First Flight",
        "question": "Why was the young seagull afraid to fly?",
        "subject": "English",
        "language": "English",
    },
    {
        "label": "தமிழ் · அன்னை மொழியே",
        "question": "அன்னை மொழியின் சிறப்புகள் யாவை?",
        "subject": "Tamil",
        "language": "தமிழ்",
    },
    {
        "label": "Mathematics · Cartesian Product",
        "question": "A = {1, 2}, B = {3, 4} எனில் A × B காண்க.",
        "subject": "Mathematics",
        "language": "தமிழ்",
    },
    {
        "label": "Tanglish · Learn your way",
        "question": "Young seagull yen parakka bayapattathu?",
        "subject": "English",
        "language": "Tanglish",
    },
]

ASSETS = BASE_DIR / "frontend" / "assets"

def asset_image(name, alt):
    encoded = base64.b64encode((ASSETS / name).read_bytes()).decode("ascii")
    size = 46 if name == "logo.png" else 230
    return f'<img src="data:image/png;base64,{encoded}" alt="{alt}" width="{size}" style="display:block;width:100%;max-width:{size}px;height:auto;object-fit:contain">' 

LOGO = asset_image("logo.png", "EduNex logo")
HERO_ART = asset_image("hero.png", "Book and graduation cap")


# ==========================================
# API CLIENT
# ==========================================

@st.cache_data(ttl=15, show_spinner=False)
def get_health():

    try:
        response = httpx.get(
            f"{API_URL}/health",
            timeout=5,
        )

        result = response.json()

        return {
            **result,
            "reachable": True,
            "healthy": (
                response.status_code == 200
                and result.get("status") == "healthy"
            ),
        }

    except (httpx.HTTPError, ValueError):
        return {
            "reachable": False,
            "healthy": False,
        }


def ask_backend(question, subject, language):

    payload = {
        "query": question,
        "response_language": language,
    }

    if subject is not None:
        payload["subject"] = subject

    try:

        response = httpx.post(
            f"{API_URL}/chat",
            json=payload,
            timeout=httpx.Timeout(
                600.0,
                connect=5.0,
            ),
        )

        response.raise_for_status()

        result = response.json()

        if not isinstance(result, dict):
            raise ValueError("Invalid response")

        if "answer" not in result:
            raise ValueError("Missing answer")

        return result

    except httpx.TimeoutException:
        message = (
            "The service took too long to respond. "
            "Please try again."
        )

    except httpx.ConnectError:
        message = (
            "Unable to connect to the curriculum API. "
            "Check whether the Docker backend is running."
        )

    except httpx.HTTPStatusError as exc:
        try:
            body = exc.response.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        reason = body.get("reason")
        messages = {
            "language_mismatch_tamil": "A reliable Tamil explanation could not be generated. Please retry or rephrase the question.",
            "language_mismatch_tanglish": "A reliable Tanglish explanation could not be generated. Please retry or rephrase the question.",
            "language_mismatch_english": "A reliable English explanation could not be generated. Please retry.",
            "provider_rate_limited": "The AI provider is temporarily rate limited. Please wait a minute and try again.",
            "retrieval_failed": "Textbook search is temporarily unavailable. Please try again shortly.",
        }
        message = messages.get(reason) if isinstance(reason, str) else None
        if not message:
            message = f"The API returned HTTP {exc.response.status_code}. Please try again."
        return {
            "status": "error", "answer": message, "citations": [],
            "reason": reason if isinstance(reason, str) else None,
            "usage": body.get("usage") if isinstance(body.get("usage"), dict) else {},
            "latency": body.get("latency") if isinstance(body.get("latency"), dict) else {},
            "model": body.get("model"), "response_language": body.get("response_language"),
        }

    except (httpx.HTTPError, ValueError):
        message = (
            "The service returned an unexpected response. "
            "Please try again."
        )

    return {
        "status": "error",
        "answer": message,
        "citations": [],
        "usage": {},
        "latency": {},
    }


# ==========================================
# SESSION MANAGEMENT
# ==========================================

def create_chat():

    chat_id = uuid.uuid4().hex

    st.session_state.chats[chat_id] = {
        "title": "New conversation",
        "messages": [],
    }

    st.session_state.active_chat = chat_id
    st.session_state.pending_question = None


if "chats" not in st.session_state:
    st.session_state.chats = {}
    create_chat()

if "subject" not in st.session_state:
    st.session_state.subject = "All subjects"

if "language" not in st.session_state:
    st.session_state.language = "Auto detect"

if "show_metrics" not in st.session_state:
    st.session_state.show_metrics = True


def open_chat(chat_id):

    st.session_state.active_chat = chat_id
    st.session_state.pending_question = None


def select_example(example):

    st.session_state.subject = example["subject"]
    st.session_state.language = example["language"]
    st.session_state.pending_question = example["question"]


def delete_current_chat():

    chat_id = st.session_state.active_chat

    st.session_state.chats.pop(chat_id, None)

    if st.session_state.chats:
        st.session_state.active_chat = next(
            reversed(st.session_state.chats)
        )
        st.session_state.pending_question = None
    else:
        create_chat()


# ==========================================
# SIDEBAR
# ==========================================

health = get_health()

with st.sidebar:

    st.html(
        f"""
        <div class="brand">
            <div class="brand-logo" style="width:46px;height:46px;flex:0 0 46px;overflow:hidden">{LOGO}</div>
            <div>
                <div class="brand-name">
                    Edu<span>Nex</span>
                </div>
                <div class="brand-subtitle">
                    The next era of learning.
                </div>
            </div>
        </div>
        """,
    )

    st.button(
        "＋  New conversation",
        type="primary",
        use_container_width=True,
        on_click=create_chat,
    )

    st.html(
        '<div class="section-label">CURRICULUM</div>',
    )

    st.radio(
        "Select subject",
        options=list(SUBJECTS),
        key="subject",
        label_visibility="collapsed",
    )

    st.html(
        '<div class="section-label">RESPONSE LANGUAGE</div>',
    )

    st.selectbox(
        "Response language",
        options=list(LANGUAGES),
        key="language",
        label_visibility="collapsed",
    )

    st.html(
        '<div class="section-label">RECENT CONVERSATIONS</div>',
    )

    chat_ids = list(
        reversed(st.session_state.chats)
    )

    for chat_id in chat_ids[:3]:

        chat = st.session_state.chats[chat_id]

        active = (
            chat_id == st.session_state.active_chat
        )

        prefix = "● " if active else "○ "

        st.button(
            prefix + chat["title"],
            key=f"chat_{chat_id}",
            use_container_width=True,
            on_click=open_chat,
            args=(chat_id,),
        )

    if len(chat_ids) > 3:

        with st.expander("Show more"):

            for chat_id in chat_ids[3:]:

                st.button(
                    st.session_state.chats[chat_id]["title"],
                    key=f"more_{chat_id}",
                    use_container_width=True,
                    on_click=open_chat,
                    args=(chat_id,),
                )

    with st.expander("Conversation settings"):

        st.toggle(
            "Show response metrics",
            key="show_metrics",
        )

        st.button(
            "Delete current conversation",
            use_container_width=True,
            on_click=delete_current_chat,
        )

    st.divider()

    with st.expander("System information"):

        st.write(
            "API: Connected"
            if health.get("reachable")
            else "API: Unavailable"
        )

        st.write(
            "Qdrant: Connected"
            if health.get("qdrant_connected")
            else "Qdrant: Unavailable"
        )

        if "verified_vectors" in health:
            st.write(
                "Verified vectors:",
                health["verified_vectors"],
            )

        if "development_vectors" in health:
            st.write(
                "Development vectors:",
                health["development_vectors"],
            )

        st.write(
            "Generation:",
            "Configured"
            if health.get("generation_configured")
            else "Unavailable",
        )

        if st.button("Refresh system status"):
            get_health.clear()
            st.rerun()

    st.caption(
        "Tamil Nadu State Board · Class 10"
    )

    st.caption(
        "Session history is not stored permanently."
    )


# ==========================================
# HEADER
# ==========================================

online = health.get("healthy", False)

status_class = (
    "status-online" if online else "status-offline"
)

status_text = (
    "● System online" if online
    else "● Service unavailable"
)

st.html(
    f"""
    <div class="topbar">
        <div>
            <div class="topbar-title">
                EduNex · Learning workspace
            </div>
            <div class="topbar-subtitle">
                Class 10 / Tamil Nadu State Board
            </div>
        </div>
        <div class="{status_class}">
            {status_text}
        </div>
    </div>
    """,
)

if not online:
    st.warning(
        "The backend is not ready. "
        "Start Docker Compose or refresh system status."
    )


# ==========================================
# ANSWER RENDERING
# ==========================================

def escape(value):

    return html.escape(
        str(value if value is not None else "—")
    )


def render_answer_text(answer):

    # Convert common LaTeX delimiters into
    # Streamlit-compatible Markdown math.

    answer = re.sub(
        r"\\\[(.*?)\\\]",
        lambda match: "\n$$\n"
        + match.group(1)
        + "\n$$\n",
        answer,
        flags=re.DOTALL,
    )

    answer = re.sub(
        r"\\\((.*?)\\\)",
        lambda match: "$"
        + match.group(1)
        + "$",
        answer,
        flags=re.DOTALL,
    )

    st.markdown(
        answer,
        unsafe_allow_html=False,
    )


def render_sources(citations):

    if not citations:
        return

    with st.expander(
        f"Textbook references · {len(citations)}",
        expanded=True,
    ):

        for source in citations:

            verification = (
                "Source reviewed"
                if source.get("accuracy_verified") is True
                else "Not verified"
            )

            st.html(
                f"""
                <div class="source-card">
                    <div class="source-id">
                        [{escape(source.get("citation_id"))}]
                        · {escape(verification)}
                    </div>

                    <div class="source-title">
                        {escape(source.get("chapter"))}
                    </div>

                    <div class="source-meta">
                        Subject:
                        {escape(source.get("subject"))}
                        · Medium:
                        {escape(source.get("medium"))}
                    </div>

                    <div class="source-meta">
                        Printed page:
                        {escape(source.get("printed_page"))}
                        · PDF page:
                        {escape(source.get("pdf_page"))}
                    </div>

                    <div class="source-meta">
                        {escape(source.get("section"))}
                    </div>

                    <div class="source-file">
                        {escape(source.get("source"))}
                    </div>
                </div>
                """,
            )


def render_metrics(result):

    if not st.session_state.show_metrics:
        return

    latency = result.get("latency") or {}
    usage = result.get("usage") or {}

    if not latency and not usage:
        return

    with st.expander("Response analytics"):

        col1, col2, col3 = st.columns(3)

        def seconds(key):

            value = latency.get(key)

            return (
                f"{value:.2f}s"
                if isinstance(value, (int, float))
                else "—"
            )

        col1.metric(
            "Total latency",
            seconds("total_seconds"),
        )

        col2.metric(
            "Retrieval",
            seconds("retrieval_seconds"),
        )

        col3.metric(
            "Generation",
            seconds("generation_seconds"),
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "Input tokens",
            usage.get("prompt_tokens", "—"),
        )

        col5.metric(
            "Output tokens",
            usage.get("completion_tokens", "—"),
        )

        col6.metric(
            "Total tokens",
            usage.get("total_tokens", "—"),
        )

        st.caption(
            f"Model: {result.get('model') or 'Not used'}"
        )

        st.caption(
            "Response language: "
            f"{result.get('response_language', '—')}"
        )


def render_assistant(result):

    status = result.get("status")

    if status == "refused":
        st.warning("Insufficient verified textbook evidence")

    elif status == "blocked":
        st.warning("Generation blocked by configuration")

    elif status == "error":
        st.error("Service temporarily unavailable")

    render_answer_text(
        str(result.get("answer", ""))
    )

    render_sources(
        result.get("citations") or []
    )

    render_metrics(result)


# ==========================================
# MAIN CHAT WORKSPACE
# ==========================================

active_chat = st.session_state.chats[
    st.session_state.active_chat
]

messages = active_chat["messages"]

if not messages:
    st.html(f"""
        <div class="hero" style="display:grid;grid-template-columns:minmax(0,1fr) minmax(100px,30%);align-items:center;text-align:left;gap:18px">
            <div class="hero-copy">
                <div class="eyebrow">DESIGNED FOR CLASS 10 STUDENTS</div>
                <h1>Your curriculum.<br><span>Your language.</span><br>Your future.</h1>
                <p>An intelligent learning companion for Tamil Nadu State Board Class 10 students. Understand concepts, explore literature and solve mathematics in your preferred language using the available textbook chapters.</p>
            </div>
            <div class="hero-art" style="max-width:230px;width:100%">{HERO_ART}</div>
        </div>
    """)
    card_labels = [
        ":material/menu_book:　English  ↗\n\nExplore prose, poetry and literature.",
        ":material/translate:　தமிழ்  ↗\n\nதமிழ் மொழியும் இலக்கியமும்.",
        ":material/calculate:　Mathematics  ↗\n\nUnderstand every step of the solution.",
        ":material/forum:　Tanglish  ↗\n\nLearn comfortably in your own language.",
    ]
    with st.container(key="subject_cards"):
        for row_start in (0, 2):
            columns = st.columns(2)
            for offset, column in enumerate(columns):
                index = row_start + offset
                with column:
                    st.button(card_labels[index], key=f"example_{index}",
                              use_container_width=True, on_click=select_example,
                              args=(EXAMPLES[index],), disabled=not online,
                              help=EXAMPLES[index]["question"])
    st.html('<div class="footer-note">Class 10 · Tamil Nadu State Board · Textbook-grounded AI</div>')


# ==========================================
# DISPLAY CONVERSATION
# ==========================================

for message in messages:

    if message["role"] == "user":

        with st.chat_message(
            "user",
            avatar="👤",
        ):
            st.markdown(message["content"])

    else:

        with st.chat_message(
            "assistant",
            avatar=str(ASSETS / "logo.png"),
        ):
            render_assistant(message["result"])


# ==========================================
# CHAT INPUT
# ==========================================

typed_question = st.chat_input(
    "Ask EduNex a question from your textbook...",
    max_chars=1000,
    disabled=not online,
)

pending = st.session_state.pop(
    "pending_question",
    None,
)

question = typed_question or pending

if question and online:

    question = question.strip()

    if question:

        if not messages:
            active_chat["title"] = (
                question[:32] + "..."
                if len(question) > 32
                else question
            )

        messages.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message(
            "user",
            avatar="👤",
        ):
            st.markdown(question)

        with st.chat_message(
            "assistant",
            avatar=str(ASSETS / "logo.png"),
        ):

            with st.spinner(
                "Searching textbooks and preparing your answer..."
            ):

                result = ask_backend(
                    question=question,
                    subject=SUBJECTS[
                        st.session_state.subject
                    ],
                    language=LANGUAGES[
                        st.session_state.language
                    ],
                )

            messages.append({
                "role": "assistant",
                "result": result,
            })

        st.rerun()
