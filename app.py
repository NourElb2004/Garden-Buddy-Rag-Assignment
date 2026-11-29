"""Streamlit chat interface for Garden Buddy."""

import streamlit as st

from garden_rag import generate_answer, search


st.set_page_config(
    page_title="Garden Buddy",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root {
        --forest: #294b36;
        --leaf: #55765b;
        --sage: #e7eee3;
        --cream: #f7f7f1;
        --ink: #26352b;
        --muted: #68746a;
        --line: #dce4d7;
      }
      html, body, [data-testid="stAppViewContainer"], .stApp {
        background: var(--cream) !important;
        color: var(--ink) !important;
      }
      [data-testid="stHeader"] { background: var(--cream); }
      [data-testid="stMarkdownContainer"],
      [data-testid="stMarkdownContainer"] p,
      [data-testid="stCaptionContainer"],
      [data-testid="stWidgetLabel"],
      [data-testid="stWidgetLabel"] p,
      label, .stMarkdown, .stCaption { color: var(--ink); }
      [data-testid="stCaptionContainer"] { color: var(--muted); }
      [data-testid="stSidebar"] {
        background: var(--leaf);
        border-right: 1px solid var(--line);
      }
      [data-testid="stSidebar"] h2 { color: #ffffff; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
      [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
      [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
      [data-testid="stSidebar"] label {
        color: #ffffff !important;
      }
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #edf3ec !important;
      }
      [data-testid="stSidebar"] [data-testid="stRadio"]
      [role="radio"][aria-checked="true"] > div:first-child {
        border-color: #000000 !important;
      }
      [data-testid="stSidebar"] [data-testid="stRadio"]
      [role="radio"][aria-checked="true"] > div:first-child > div {
        background-color: #000000 !important;
      }
      [data-testid="stSidebar"] [data-testid="stRadio"]
      [role="radio"][aria-checked="true"] svg {
        fill: #000000 !important;
        color: #000000 !important;
      }
      [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.28); }
      [data-testid="stSidebar"] [data-testid="stAlert"] {
        background: #dce8d9 !important;
        border-color: #c5d6c1;
      }
      [data-testid="stSidebar"] [data-testid="stAlert"] *,
      [data-testid="stSidebar"] [data-testid="stAlert"] p {
        color: #294b36 !important;
      }
      [data-testid="stSidebar"] .stButton > button {
        background: #dce8d9;
        border-color: #c5d6c1;
        color: var(--forest);
      }
      [data-testid="stSidebar"] .stButton > button:hover {
        background: #cbdcc7;
        border-color: #aec5aa;
        color: var(--forest);
      }
      [data-testid="stSidebar"] .stButton > button:focus-visible {
        outline-color: #ffffff;
        border-color: var(--forest);
      }
      .hero { padding: 1.5rem 0 .8rem; }
      .hero h1 {
        color: var(--forest);
        letter-spacing: -.045em;
        font-size: 2.7rem;
        margin-bottom: .25rem;
      }
      .hero p { color: var(--muted); font-size: 1.05rem; }
      [data-testid="stChatMessage"] {
        border: 1px solid var(--line);
        border-radius: 18px;
        background: #fffefa;
        padding: 1rem 1.15rem;
        box-shadow: 0 3px 14px rgba(41, 75, 54, .045);
      }
      [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: var(--sage);
        border-color: #d4e0d0;
      }
      .stButton > button {
        border-radius: 12px;
        border: 1px solid #45694c;
        background: var(--leaf);
        color: #ffffff;
        font-weight: 600;
        transition: background .15s ease, border-color .15s ease;
      }
      .stButton > button p,
      .stButton > button span,
      .stButton > button div {
        color: #ffffff !important;
      }
      .stButton > button:hover {
        background: var(--forest);
        border-color: var(--forest);
        color: #ffffff;
      }
      .stButton > button:focus-visible {
        outline: 3px solid #d9e7d4;
        outline-offset: 2px;
        border-color: #ffffff;
      }
      .stButton > button:active {
        background: #203c2a;
        border-color: #203c2a;
        color: #ffffff;
      }
      [data-testid="stSidebar"] .stButton > button p,
      [data-testid="stSidebar"] .stButton > button span,
      [data-testid="stSidebar"] .stButton > button div {
        color: var(--forest) !important;
      }
      [data-testid="stChatInput"] textarea {
        background: #fffefa;
        border: 1px solid #cbd9c7;
        border-radius: 14px;
        color: var(--ink) !important;
        padding: 0.8rem 1.1rem !important;
        resize: none;
        min-height: 3.2rem;
      }
      [data-testid="stChatInput"] textarea::placeholder { color: #788278; opacity: 1; }
      [data-testid="stBottom"] { background: var(--cream) !important; }
      [data-testid="stBottom"] > div { background: var(--cream) !important; }
      [data-testid="stChatInput"] button {
        background: var(--forest) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px;
      }
      [data-testid="stChatInput"] textarea:focus {
        border-color: var(--leaf);
        box-shadow: 0 0 0 2px rgba(85, 118, 91, .14);
      }
      [data-testid="stExpander"] {
        background: #f0f4ed;
        border: 1px solid var(--line);
        border-radius: 14px;
      }
      [data-testid="stAlert"] {
        background: #e8efe4 !important;
        border: 1px solid #d4e0d0;
        color: var(--forest) !important;
      }
      [data-testid="stAlert"] * { color: var(--forest) !important; }
      [data-testid="stSlider"] [role="slider"] {
        background: #ffffff;
        border: 2px solid var(--leaf);
        box-shadow: 0 0 0 1px #ffffff;
      }
      hr { border-color: var(--line); }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🌿 Garden Buddy")
    st.caption("A gardening guide, grounded in Utah State University Extension PDFs.")
    st.divider()
    answer_mode = st.radio(
        "Choose how answers are generated",
        [
            "Provided garden guides (RAG)",
            "Model's pretrained knowledge (no RAG)",
        ],
        index=0,
        help=(
            "RAG uses the provided garden guides as context. No RAG asks the model "
            "to answer without retrieving or considering those documents."
        ),
    )
    use_rag = answer_mode == "Provided garden guides (RAG)"
    top_k = 3
    if use_rag:
        top_k = st.slider("Sources per answer", min_value=1, max_value=5, value=3)
        st.caption("More sources can add context, but may include less relevant passages.")
    if use_rag:
        st.info("Planting dates and climate advice in these guides reflect Utah conditions.")
    else:
        st.info("No garden-guide documents are used in this mode. Check advice against your local growing conditions.")
    if st.button("Start a new chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption("Answers can be imperfect. Open the cited guide pages to verify important advice.")

st.markdown(
    """
    <div class="hero">
      <h1>🌿 Garden Buddy</h1>
      <p>Practical growing advice from trusted garden guides. What are you growing?</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown("**Try asking**")
    prompts = [
        "How often should I water tomatoes?",
        "How deep should I plant carrot seeds?",
        "What soil does basil prefer?",
    ]
    cols = st.columns(len(prompts))
    for col, prompt in zip(cols, prompts):
        if col.button(prompt, use_container_width=True):
            st.session_state.pending_prompt = prompt
            st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("mode"):
            st.caption(f"Answer mode: {message['mode']}")
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander(f"📚 Sources ({len(message['sources'])})"):
                for source in message["sources"]:
                    st.markdown(
                        f"**{source['source']}** · page {source['page']}  "
                        f"\nSimilarity: `{source['score']:.3f}`"
                    )
                    if source.get("text"):
                        st.caption(source["text"])

prompt = st.chat_input("Ask about planting, watering, soil, or harvesting…")
if not prompt:
    prompt = st.session_state.pop("pending_prompt", None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            if use_rag:
                spinner_text = "Searching the garden guides and generating an answer…"
                mode_label = "Provided garden guides (RAG)"
            else:
                spinner_text = "Generating an answer from pretrained knowledge…"
                mode_label = "Model's pretrained knowledge (no RAG)"

            with st.spinner(spinner_text):
                if use_rag:
                    results = search(prompt, top_k=top_k)
                    answer = generate_answer(prompt, results)
                else:
                    results = None
                    answer = generate_answer(prompt)

            st.markdown(answer)
            st.caption(f"Answer mode: {mode_label}")
            sources = []
            if results is not None:
                sources = [
                    {
                        "source": chunk["source"],
                        "page": chunk["page"],
                        "score": score,
                        "text": chunk["text"],
                    }
                    for chunk, score in results
                ]
                with st.expander(f"📚 Sources ({len(sources)})"):
                    for source in sources:
                        st.markdown(
                            f"**{source['source']}** · page {source['page']}  "
                            f"\nSimilarity: `{source['score']:.3f}`"
                        )
                        st.caption(source["text"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "mode": mode_label,
                }
            )
        except FileNotFoundError:
            message = "I couldn't find the gardening index. Please build it with `python garden_rag.py index`, then restart the app."
            st.error(message)
            st.session_state.messages.append({"role": "assistant", "content": message})
        except Exception as error:
            message = f"I couldn't generate an answer: {error}"
            st.error(message)
            st.session_state.messages.append({"role": "assistant", "content": message})
