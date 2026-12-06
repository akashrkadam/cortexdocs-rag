import json
import requests
import streamlit as st

from config import API_URL

CHAT_ENDPOINT = f"{API_URL}/chat/stream"
INDEX_ENDPOINT = f"{API_URL}/index"
HEALTH_ENDPOINT = f"{API_URL}/health"
DELETE_ENDPOINT = f"{API_URL}/documents"

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual design ----------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f7f8fc; }
    [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e8eaf1; }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
    .main .block-container { max-width: 1180px; padding-top: 2.0rem; padding-bottom: 5rem; }
    .brand-row { display:flex; align-items:center; gap:14px; margin-bottom:4px; }
    .brand-icon { width:48px; height:48px; border-radius:15px; display:flex; align-items:center; justify-content:center;
        background:linear-gradient(135deg,#5b6df8,#8b5cf6); color:white; font-size:25px; box-shadow:0 8px 20px #6675ed33; }
    .brand-title { font-size:2rem; font-weight:800; letter-spacing:-.7px; color:#171a2b; line-height:1.1; }
    .brand-subtitle { color:#73798b; font-size:.95rem; margin:6px 0 22px 62px; }
    .top-card { background:white; border:1px solid #e9ebf3; border-radius:17px; padding:15px 18px; }
    .metric-label { color:#777e91; font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.5px; }
    .metric-value { color:#20243a; font-size:1.55rem; font-weight:800; margin-top:3px; }
    .section-title { color:#20243a; font-weight:750; font-size:1.12rem; margin:18px 0 8px 0; }
    .welcome-card { background:linear-gradient(135deg,#eef1ff 0%,#f8f5ff 60%,#ffffff 100%); border:1px solid #e3e6fb; border-radius:20px; padding:27px 28px; margin:18px 0 22px 0; }
    .welcome-title { font-size:1.45rem; font-weight:800; color:#242943; margin-bottom:5px; }
    .welcome-copy { color:#69718a; font-size:.94rem; }
    .small-muted { color:#858b9c; font-size:.82rem; }
    div[data-testid="stChatMessage"] { background:#fff; border:1px solid #eceef4; border-radius:16px; padding:14px 16px; margin-bottom:12px; }
    div[data-testid="stChatInput"] { border-radius:16px; }
    .stButton > button { border-radius:11px; font-weight:600; min-height:2.55rem; }
    div[data-testid="stFileUploader"] { background:#fafbff; border:1px dashed #cbd0e3; border-radius:14px; padding:8px; }
    .sidebar-brand { font-size:1.1rem; font-weight:800; color:#20243a; margin-bottom:2px; }
    .sidebar-caption { color:#81879a; font-size:.8rem; margin-bottom:18px; }
    .status-pill { display:inline-block; border-radius:99px; padding:5px 10px; font-size:.78rem; font-weight:700; }
    .status-ready { background:#e8f8ef; color:#16834b; }
    .status-wait { background:#fff4dd; color:#9a6900; }
    .status-off { background:#ffebeb; color:#b43b3b; }
    .stProgress > div > div > div > div { background:linear-gradient(90deg,#6675f5,#9a67ee); }
</style>
""", unsafe_allow_html=True)


def check_api_health():
    try:
        response = requests.get(HEALTH_ENDPOINT, timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def response_error_message(error):
    response = getattr(error, "response", None)
    if response is not None:
        try:
            payload = response.json()
            return payload.get("detail", str(error))
        except ValueError:
            pass
    return str(error)


def upload_and_index_pdfs(uploaded_files):
    files = [
        ("files", (item.name, item.getvalue(), "application/pdf"))
        for item in uploaded_files
    ]
    response = requests.post(INDEX_ENDPOINT, files=files, timeout=(10, 600))
    response.raise_for_status()
    return response.json()


def delete_knowledge_base():
    response = requests.delete(DELETE_ENDPOINT, timeout=30)
    response.raise_for_status()
    return response.json()


def stream_rag_answer(question, history, answer_placeholder):
    answer, citations, sources = "", [], {}
    response = requests.post(
        CHAT_ENDPOINT,
        json={"question": question, "history": history},
        stream=True,
        timeout=(10, 600),
    )
    response.raise_for_status()
    try:
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            event = json.loads(line)
            event_type = event.get("type")
            if event_type == "token":
                answer += event.get("content", "")
                answer_placeholder.markdown(answer + "▌")
            elif event_type == "final":
                citations = event.get("citations", [])
                sources = event.get("sources", {})
            elif event_type == "error":
                raise RuntimeError(event.get("message", "The response could not be generated."))
    finally:
        response.close()
    answer_placeholder.markdown(answer or "I couldn't generate an answer for that question.")
    return answer, citations, sources


def submit_question(question, health):
    if not question or not health or not health.get("knowledge_base_ready"):
        return
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    history = st.session_state.messages[:-1]
    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            with st.spinner("Searching your documents and generating an answer..."):
                answer, citations, sources = stream_rag_answer(question, history, placeholder)
            if citations:
                with st.expander(f"📎 Sources used ({len(citations)})"):
                    for citation in citations:
                        st.markdown(f"- {citation}")
            st.session_state.messages.append({
                "role": "assistant", "content": answer,
                "citations": citations, "sources": sources,
            })
        except requests.exceptions.Timeout:
            placeholder.error("The request timed out. Please try again.")
        except requests.exceptions.ConnectionError:
            placeholder.error("Cannot connect to FastAPI. Check that the backend is running.")
        except requests.exceptions.HTTPError as error:
            placeholder.error(f"{response_error_message(error)}")
        except Exception as error:
            placeholder.error(f"Something went wrong: {error}")


# ---------- Session state ----------
for key, default in {
    "messages": [],
    "index_notice": None,
    "delete_notice": None,
    "confirm_delete": False,
    "pending_prompt": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

health = check_api_health()
api_online = health is not None
kb_ready = bool(api_online and health.get("knowledge_base_ready"))
indexed_docs = health.get("indexed_documents", []) if api_online else []

# ---------- Sidebar: document workspace ----------
with st.sidebar:
    st.markdown('<div class="sidebar-brand">📚 Your workspace</div><div class="sidebar-caption">Manage documents and knowledge base</div>', unsafe_allow_html=True)

    if not api_online:
        st.error("Backend disconnected")
        st.caption("Start the FastAPI container, then refresh this page.")
    elif kb_ready:
        st.markdown('<span class="status-pill status-ready">● Knowledge base ready</span>', unsafe_allow_html=True)
        st.caption("Your documents are indexed and ready for questions.")
        m1, m2 = st.columns(2)
        m1.metric("Documents", len(indexed_docs))
        m2.metric("Pages", health.get("indexed_pages", 0))
        st.metric("Searchable chunks", health.get("indexed_chunks", 0))
    else:
        st.markdown('<span class="status-pill status-wait">● Waiting for documents</span>', unsafe_allow_html=True)
        st.caption("Upload PDFs and process them to start chatting.")

    st.divider()
    st.markdown("**Add documents**")
    uploaded_files = st.file_uploader(
        "Choose PDF files", type=["pdf"], accept_multiple_files=True,
        help="Processing a new selection replaces the currently indexed knowledge base.",
        label_visibility="collapsed",
    )
    if uploaded_files:
        total_mb = sum(file.size for file in uploaded_files) / (1024 * 1024)
        st.caption(f"{len(uploaded_files)} file(s) selected · {total_mb:.1f} MB")
        with st.expander("Review selected files", expanded=False):
            for file in uploaded_files:
                st.write(f"📄 {file.name}")

    if st.button("⚡ Process documents", use_container_width=True,
                 type="primary", disabled=(not uploaded_files or not api_online)):
        try:
            with st.spinner("Uploading, extracting and indexing your PDFs. This may take a few minutes..."):
                result = upload_and_index_pdfs(uploaded_files)
            st.session_state.index_notice = (
                f"Indexed {len(result.get('documents', []))} document(s), "
                f"{result.get('pages', 0)} pages and {result.get('chunks', 0)} chunks."
            )
            st.session_state.messages = []
            st.rerun()
        except requests.exceptions.RequestException as error:
            st.error(f"Processing failed: {response_error_message(error)}")
        except Exception as error:
            st.error(f"Processing failed: {error}")

    if st.session_state.index_notice:
        st.success(st.session_state.index_notice)
        st.session_state.index_notice = None

    if indexed_docs:
        st.divider()
        st.markdown("**Indexed documents**")
        for name in indexed_docs:
            st.markdown(f"📄 `{name}`")

    st.divider()
    with st.expander("⚙️ Knowledge base actions"):
        st.caption("Deleting the knowledge base removes indexed documents and their vectors. It does not only clear chat history.")
        if st.button("Delete all indexed documents", use_container_width=True,
                     disabled=(not api_online or not kb_ready)):
            st.session_state.confirm_delete = True
        if st.session_state.confirm_delete:
            st.warning("This permanently removes the current indexed knowledge base.")
            yes, no = st.columns(2)
            with yes:
                if st.button("Confirm delete", type="primary", use_container_width=True):
                    try:
                        result = delete_knowledge_base()
                        st.session_state.messages = []
                        st.session_state.delete_notice = result.get("message", "Knowledge base deleted.")
                        st.session_state.confirm_delete = False
                        st.rerun()
                    except requests.exceptions.RequestException as error:
                        st.error(f"Deletion failed: {response_error_message(error)}")
            with no:
                if st.button("Cancel", use_container_width=True):
                    st.session_state.confirm_delete = False
                    st.rerun()

    if st.session_state.delete_notice:
        st.info(st.session_state.delete_notice)
        st.session_state.delete_notice = None

    st.divider()
    left, right = st.columns(2)
    with left:
        if st.button("＋ New chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with right:
        if st.button("↻ Refresh", use_container_width=True):
            st.rerun()

# ---------- Main workspace ----------
st.markdown('<div class="brand-row"><div class="brand-icon">▤</div><div class="brand-title">RAG Document Assistant</div></div>', unsafe_allow_html=True)
st.markdown('<div class="brand-subtitle">A smarter way to explore, search and understand your documents.</div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown('<div class="top-card"><div class="metric-label">Backend</div><div class="metric-value">🟢 Online</div></div>' if api_online else '<div class="top-card"><div class="metric-label">Backend</div><div class="metric-value">🔴 Offline</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="top-card"><div class="metric-label">Knowledge base</div><div class="metric-value">{"Ready" if kb_ready else "Not ready"}</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="top-card"><div class="metric-label">Documents indexed</div><div class="metric-value">{len(indexed_docs)}</div></div>', unsafe_allow_html=True)

if not api_online:
    st.error("The FastAPI backend is unavailable. Start your Docker services and refresh the page.")
elif not kb_ready:
    st.markdown('''<div class="welcome-card"><div class="welcome-title">Your document workspace is ready ✨</div><div class="welcome-copy">Upload one or more PDF documents from the sidebar and select <b>Process documents</b>. Once indexing is complete, you can ask questions and explore answers grounded in your files.</div></div>''', unsafe_allow_html=True)
    st.info("Your chat will become available after at least one PDF has been processed.")
else:
    st.markdown('<div class="section-title">💬 Ask your documents</div>', unsafe_allow_html=True)
    st.caption("Ask a question in natural language. Answers are generated using the indexed PDF content.")

    if not st.session_state.messages:
        st.markdown('''<div class="welcome-card"><div class="welcome-title">What would you like to know?</div><div class="welcome-copy">Start with a suggested question or type your own below.</div></div>''', unsafe_allow_html=True)
        prompts = [
            "Summarize the main ideas in these documents.",
            "What are the most important concepts?",
            "Explain a topic step by step.",
        ]
        pcols = st.columns(3)
        for index, prompt in enumerate(prompts):
            with pcols[index]:
                if st.button(prompt, key=f"suggestion_{index}", use_container_width=True):
                    st.session_state.pending_prompt = prompt
                    st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("citations"):
                with st.expander(f"📎 Sources ({len(message['citations'])})"):
                    for citation in message["citations"]:
                        st.markdown(f"- {citation}")

    typed_question = st.chat_input("Ask something about your PDFs...")
    question = st.session_state.pending_prompt or typed_question
    if question:
        st.session_state.pending_prompt = None
        submit_question(question, health)
        st.rerun()

if kb_ready:
    st.markdown('<div class="small-muted">Tip: Ask follow-up questions to explore the same documents in more depth.</div>', unsafe_allow_html=True)
