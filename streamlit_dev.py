import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_classic.chains import create_history_aware_retriever
from langchain_openai import ChatOpenAI
import os
import sqlite3
import time
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

# Paperless URL for building clickable source links
paperless_url = os.getenv("PAPERLESS_URL", "http://localhost:8000")
embed_db = os.getenv("EMBED_DB", "documents_db")

# Embeddings MUST match what the watcher used (Ollama bge-m3).
embeddings = OllamaEmbeddings(
    model=os.getenv("OLLAMA_EMBEDDING_MODEL"),
    base_url=os.getenv("OLLAMA_URL"),
)
embed_db = "documents_db"

# LLM for generating answers - can be Ollama or OpenAI depending on PROVIDER
provider = os.getenv("PROVIDER", "ollama").upper()
if provider == "OLLAMA":
    llm = ChatOllama(model=os.getenv("OLLAMA_CHAT_MODEL"), base_url=os.getenv("OLLAMA_URL"))
elif provider == "OPENAI":
    llm = ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL"), api_key=os.getenv("OPENAI_API_KEY"))
else:
    raise ValueError(f"Unknown provider: {provider}")

# Load the vector DB that the watcher built
if Path(embed_db + "/index.faiss").is_file():
    vector_db = FAISS.load_local(
        embed_db,
        embeddings,
        allow_dangerous_deserialization=True,
    )
else:
    raise FileNotFoundError(
        f"Vector DB not found at {embed_db}/index.faiss. "
        "Run watcher.py first to build it."
    )

# ---------------------------------------------------------------------------
# Chat History SQLite Setup
# ---------------------------------------------------------------------------
chat_db_path = Path(embed_db) / "chat_history.db"

def init_chat_db():
    conn = sqlite3.connect(chat_db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            role TEXT,
            content TEXT,
            sources TEXT,
            followups TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(session_id) REFERENCES chat_sessions(id)
        )
    """)
    conn.commit()
    conn.close()

init_chat_db()

def save_message(session_id, role, content, sources=None, followups=None):
    import json
    conn = sqlite3.connect(chat_db_path)
    conn.execute(
        "INSERT INTO chat_messages (session_id, role, content, sources, followups) VALUES (?, ?, ?, ?, ?)",
        (session_id, role, content, json.dumps(sources), json.dumps(followups))
    )
    conn.commit()
    conn.close()

def create_new_session(title="New Chat"):
    conn = sqlite3.connect(chat_db_path)
    cursor = conn.execute("INSERT INTO chat_sessions (title) VALUES (?)", (title,))
    session_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return session_id

def get_sessions():
    conn = sqlite3.connect(chat_db_path)
    sessions = conn.execute("SELECT id, title, created_at FROM chat_sessions ORDER BY created_at DESC").fetchall()
    conn.close()
    return sessions

def get_messages_for_session(session_id):
    import json
    conn = sqlite3.connect(chat_db_path)
    rows = conn.execute("SELECT role, content, sources, followups FROM chat_messages WHERE session_id = ? ORDER BY id ASC", (session_id,)).fetchall()
    conn.close()
    messages = []
    for row in rows:
        msg = {"role": row[0], "content": row[1]}
        try:
            msg["sources"] = json.loads(row[2]) if row[2] else None
            msg["followups"] = json.loads(row[3]) if row[3] else None
        except:
            msg["sources"] = None
            msg["followups"] = None
        messages.append(msg)
    return messages

def update_session_title(session_id, title):
    conn = sqlite3.connect(chat_db_path)
    conn.execute("UPDATE chat_sessions SET title = ? WHERE id = ?", (title, session_id))
    conn.commit()
    conn.close()

def delete_session(session_id):
    conn = sqlite3.connect(chat_db_path)
    conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
    conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
    conn.commit()
    conn.close()

retriever = vector_db.as_retriever(search_kwargs={"k": 5})

# History-aware retriever: rewrites follow-up questions into standalone ones
# using chat history, so retrieval can find the right chunks even for vague
# follow-ups like "yes what is the balance".
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", "Given the chat history and the latest user question, rewrite it as a standalone question that can be understood without the chat history. Do NOT answer the question - just rewrite it. If the question is already standalone, return it unchanged."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])
history_aware_retriever = create_history_aware_retriever(llm, retriever, rewrite_prompt)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Your name is HomeDoc. You are a helpful assistant that answers questions about the user's personal home documents (statements, forms, receipts, manuals, etc). Answer ONLY using the provided context. Be friendly and polite. Do not greet the user. Do not start your answer with phrases like 'Based on the provided context' or 'According to the context' — answer directly. Cite the document title where the answer was found. If the answer cannot be found in the context, say: \"I am unable to answer that question\". Finish the answer by suggesting 2 to 3 follow up questions based on the content. Format the follow-up questions as a numbered list (e.g., 1. Question one? 2. Question two?).\n\nIMPORTANT: At the very end of your response, on a new line, write [SOURCE: exact document title] for the document you used to answer the question. Only cite one source. If you cannot answer, do not include a source."),
    ("system", "Chat History: {chat_history}"),
    ("human", "Context: {context}\n\nQuestion: {question}"),
])

chain = prompt | llm | StrOutputParser()

# ---------------------------------------------------------------------------
# Query distillation prompt (used by the "distill" pipeline below).
# Extracts only the key nouns/verbs relevant for semantic search, dropping
# conversational filler ("what was the name of", "can you tell me", etc).
# ---------------------------------------------------------------------------
distill_prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract only the key nouns and verbs from the user's question that are relevant for semantic document search. Remove conversational filler, question words, and pronouns. Return ONLY the keywords as a short phrase, nothing else."),
    ("human", "{question}"),
])
distill_chain = distill_prompt | llm | StrOutputParser()

# ---------------------------------------------------------------------------
# LLM Title Generator (generates a 3-4 word title for the chat session)
# ---------------------------------------------------------------------------
title_prompt = ChatPromptTemplate.from_messages([
    ("system", "Based on the following user question and assistant answer, generate a concise title of 3 to 5 words that summarizes the topic. Return ONLY the title text, no quotes, no punctuation."),
    ("human", "User question: {question}\nAssistant answer: {answer}"),
])
title_chain = title_prompt | llm | StrOutputParser()

def generate_chat_title(question, answer):
    try:
        title = title_chain.invoke({"question": question, "answer": answer}).strip()
        # Clean up any stray quotes or newlines
        title = title.replace('"', '').replace('\n', ' ').strip()
        return title[:50]  # limit to 50 chars
    except Exception as e:
        print(f"[title_gen] Error: {e}")
        return question[:50]  # fallback to truncated question


def filter_chunks_by_doc_id(retrieved_chunks):
    """Keep only chunks that share the paperless_id of the top (most relevant) chunk."""
    if not retrieved_chunks:
        return []
    
    top_doc_id = retrieved_chunks[0].metadata.get("paperless_id")
    if top_doc_id is None:
        return retrieved_chunks  # fallback if metadata missing
    
    return [c for c in retrieved_chunks if c.metadata.get("paperless_id") == top_doc_id]


def retrieve_with_score_filter(query, k=10, gap_threshold=0.12):
    """Retrieve chunks using similarity search with score filtering.
    Fetches k chunks, then keeps only those before a sudden score gap (elbow method).
    Returns a list of Document objects."""
    results = vector_db.similarity_search_with_score(query, k=k)
    if not results:
        return []
    
    filtered = [results[0][0]]  # Always keep the top chunk
    for i in range(1, len(results)):
        prev_score = results[i-1][1]
        curr_score = results[i][1]
        
        # If the score jumped up significantly, stop adding chunks
        if curr_score - prev_score > gap_threshold:
            break
        filtered.append(results[i][0])
        
    return filtered


def ask(question, chat_history_messages):
    # Use score-filtered retrieval to allow multiple docs if relevant, 
    # but drop garbage. (Note: bypasses history-aware rewriter for scoring access)
    filtered_chunks = retrieve_with_score_filter(question, k=10, gap_threshold=0.12)

    context = ""
    title_to_url = {}  # Map document titles to their URLs
    seen_ids = set()
    for chunk in filtered_chunks:
        title = chunk.metadata.get("title", "?")
        paperless_id = chunk.metadata.get("paperless_id")
        context += f"[From {title}]\n{chunk.page_content}\n\n"
        # Build a map of title -> url for all unique documents
        if paperless_id and paperless_id not in seen_ids:
            url = f"{paperless_url}/paperless/api/documents/{paperless_id}/preview/"
            title_to_url[title] = url
            seen_ids.add(paperless_id)

    print("\n" + "=" * 50)
    print("CONTEXT SENT TO LLM (STANDARD):")
    print(context)
    print("=" * 50 + "\n")

    # For the answer-generation prompt, we still pass a string version of history
    chat_history_str = ""
    for m in chat_history_messages:
        if isinstance(m, HumanMessage):
            chat_history_str += f"User: {m.content}\n"
        else:
            chat_history_str += f"Assistant: {m.content}\n"

    response = chain.invoke({
        "context": context,
        "chat_history": chat_history_str,
        "question": question,
    })
    
    # Parse the LLM's cited source and match it to a URL
    import re
    sources = []
    # Flexible regex: matches [SOURCE: ...], Source: ..., source: ..., etc.
    # Case-insensitive, brackets optional
    match = re.search(r'\[?(?:SOURCE|source)[:\s]*\]?\s*(.+?)(?:\]|\n|$)', response)
    if match:
        cited_title = match.group(1).strip()
        # Case-insensitive exact match first
        cited_lower = cited_title.lower()
        matched_url = None
        matched_title = None
        for t, u in title_to_url.items():
            if t.lower() == cited_lower:
                matched_url = u
                matched_title = t
                break
        
        # Fallback: case-insensitive partial match
        if not matched_url:
            for t, u in title_to_url.items():
                t_lower = t.lower()
                if cited_lower in t_lower or t_lower in cited_lower:
                    matched_url = u
                    matched_title = t
                    break
        
        if matched_url:
            sources.append({"title": matched_title, "url": matched_url})
    
    # Remove the [SOURCE: ...] / Source: ... line from the displayed answer
    clean_response = re.sub(r'\[?(?:SOURCE|source)[:\s]*\]?\s*.+?(?:\]|\n|$)', '', response, flags=re.IGNORECASE).strip()
    
    return clean_response, sources


def ask_distill(question, chat_history_messages):
    # Stage 1: Distill the question to keywords for retrieval.
    distilled = distill_chain.invoke({"question": question}).strip()
    print(f"[distill] '{question}' -> '{distilled}'")  # debug to terminal logs

    # Stage 2: Retrieve using score filtering
    filtered_chunks = retrieve_with_score_filter(distilled, k=10, gap_threshold=0.12)

    context = ""
    title_to_url = {}  # Map document titles to their URLs
    seen_ids = set()
    for chunk in filtered_chunks:
        title = chunk.metadata.get("title", "?")
        paperless_id = chunk.metadata.get("paperless_id")
        context += f"[From {title}]\n{chunk.page_content}\n\n"
        if paperless_id and paperless_id not in seen_ids:
            url = f"{paperless_url}/paperless/api/documents/{paperless_id}/preview/"
            title_to_url[title] = url
            seen_ids.add(paperless_id)

    print("\n" + "=" * 50)
    print("CONTEXT SENT TO LLM (DISTILL):")
    print(context)
    print("=" * 50 + "\n")

    chat_history_str = ""
    for m in chat_history_messages:
        if isinstance(m, HumanMessage):
            chat_history_str += f"User: {m.content}\n"
        else:
            chat_history_str += f"Assistant: {m.content}\n"

    # Stage 3: Generate the answer using the ORIGINAL question (so the LLM
    # understands full intent) plus the retrieved context.
    response = chain.invoke({
        "context": context,
        "chat_history": chat_history_str,
        "question": question,
    })
    
    # Parse the LLM's cited source and match it to a URL
    import re
    sources = []
    match = re.search(r'\[?(?:SOURCE|source)[:\s]*\]?\s*(.+?)(?:\]|\n|$)', response)
    if match:
        cited_title = match.group(1).strip()
        # Case-insensitive exact match first
        cited_lower = cited_title.lower()
        matched_url = None
        matched_title = None
        for t, u in title_to_url.items():
            if t.lower() == cited_lower:
                matched_url = u
                matched_title = t
                break
        
        # Fallback: case-insensitive partial match
        if not matched_url:
            for t, u in title_to_url.items():
                t_lower = t.lower()
                if cited_lower in t_lower or t_lower in cited_lower:
                    matched_url = u
                    matched_title = t
                    break
        
        if matched_url:
            sources.append({"title": matched_title, "url": matched_url})
    
    # Remove the [SOURCE: ...] / Source: ... line from the displayed answer
    clean_response = re.sub(r'\[?(?:SOURCE|source)[:\s]*\]?\s*.+?(?:\]|\n|$)', '', response, flags=re.IGNORECASE).strip()
    
    return clean_response, sources, distilled


# ---------------------------------------------------------------------------
# Pipeline selector - switch between "standard" and "distill" retrieval.
#   "standard" -> ask()              (uses the user's raw question for retrieval)
#   "distill"  -> ask_distill()       (LLM distills to keywords for retrieval)
# ---------------------------------------------------------------------------
PIPELINE = "standard"

# Callback function for follow-up buttons
def set_followup(q):
    st.session_state.input_to_process = q

# Callback for sidebar session buttons
def load_session(sid):
    st.session_state.current_session_id = sid
    st.session_state.messages = get_messages_for_session(sid)
    st.session_state.input_to_process = None

def start_new_session():
    # Don't create a DB session yet. Just clear the UI.
    # The session will be created in the database when the first message is sent.
    st.session_state.current_session_id = None
    st.session_state.messages = []
    st.session_state.input_to_process = None

def delete_session_callback(sid):
    delete_session(sid)
    # If we deleted the active session, reset to a fresh, empty UI state
    if st.session_state.current_session_id == sid:
        st.session_state.current_session_id = None
        st.session_state.messages = []
    st.session_state.input_to_process = None

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "input_to_process" not in st.session_state:
    st.session_state.input_to_process = None
if "current_session_id" not in st.session_state:
    # Do NOT create a DB session on load. Just set it to None.
    # It will be created when the user types their first message.
    st.session_state.current_session_id = None
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Sidebar UI (Chat History)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("Chat History")
    if st.button("➕ New Chat", use_container_width=True, on_click=start_new_session):
        pass
    
    st.divider()
    st.subheader("Past Conversations")
    
    sessions = get_sessions()
    for sid, title, created_at in sessions:
        # Format the button label
        label = title if title else f"Session {sid}"
        # Truncate long titles
        if len(label) > 35:
            label = label[:32] + "..."
            
        # Highlight the active session
        is_active = (sid == st.session_state.current_session_id)
        btn_type = "primary" if is_active else "secondary"
        
        # Use columns to put the session button and a delete button side-by-side
        col1, col2 = st.columns([4, 1])
        with col1:
            if st.button(label, key=f"sess_{sid}", use_container_width=True, on_click=load_session, args=(sid,)):
                pass
        with col2:
            if st.button("🗑️", key=f"del_{sid}", help="Delete this chat"):
                delete_session_callback(sid)
                st.rerun()

# ---------------------------------------------------------------------------
# Main Chat UI
# ---------------------------------------------------------------------------
st.title("HomeDoc (DEV) - Home Documents Assistant")
st.caption(f"Pipeline: {PIPELINE}")
st.caption("Ask questions about your indexed personal documents (statements, forms, receipts, etc).")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Render source link if it exists in the state
        if "sources" in msg and msg["sources"]:
            st.caption("Source:")
            for s in msg["sources"]:
                st.markdown(f"- [{s['title']}]({s['url']})")
        # Render follow-up buttons if they exist in the state
        if "followups" in msg and msg["followups"]:
            for i, q in enumerate(msg["followups"]):
                st.button(q, key=f"hist_fu_{msg.get('id', i)}_{i}", on_click=set_followup, args=(q,))

# Determine the input source: prioritize injected input (from clicked buttons)
user_input = None
if st.session_state.input_to_process:
    user_input = st.session_state.input_to_process
    st.session_state.input_to_process = None  # clear so it doesn't loop

# ALWAYS render the chat input so it never disappears from the screen
typed_input = st.chat_input("Ask a question about your home documents...")
if typed_input and not user_input:
    user_input = typed_input

if user_input:
    msg_id = len(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": user_input, "id": msg_id})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Build chat history as LangChain message objects for the history-aware retriever
    chat_history_messages = []
    for m in st.session_state.messages[:-1]:  # exclude the current user input
        if m["role"] == "user":
            chat_history_messages.append(HumanMessage(content=m["content"]))
        else:
            chat_history_messages.append(AIMessage(content=m["content"]))

    with st.chat_message("assistant"):
        with st.spinner("HomeDoc is thinking..."):
            if PIPELINE == "distill":
                answer, sources, distilled = ask_distill(user_input, chat_history_messages)
                st.caption(f"Distilled query: {distilled}")
            else:
                answer, sources = ask(user_input, chat_history_messages)
        st.markdown(answer)
        
        # Extract follow-up questions (expects "1. Question?" format from the prompt)
        import re
        # Find lines starting with a number and a dot, capturing the question text
        followups = re.findall(r'(?:^|\n)\s*\d+\.\s*([A-Z0-9].*\?)', answer)
        # Clean up whitespace and limit to 3
        followups = [f.strip() for f in followups][:3]

        if sources:
            st.caption("Source:")
            for s in sources:
                st.markdown(f"- [{s['title']}]({s['url']})")
                
        if followups:
            st.caption("Suggested follow-ups:")
            for i, q in enumerate(followups):
                st.button(q, key=f"new_fu_{msg_id}_{i}", on_click=set_followup, args=(q,))

    # Save to session state (including sources and followups for re-rendering)
    assistant_msg = {
        "role": "assistant", 
        "content": answer, 
        "id": msg_id + 1,
        "sources": sources,
        "followups": followups
    }
    st.session_state.messages.append(assistant_msg)

    # --- Save to SQLite ---
    # Create a new DB session if this is the first message in a new chat
    if st.session_state.current_session_id is None:
        st.session_state.current_session_id = create_new_session()
    
    sid = st.session_state.current_session_id
    save_message(sid, "user", user_input)
    save_message(sid, "assistant", answer, sources, followups)
    
    # If this is the first message in the session, generate a title using the LLM
    if len(st.session_state.messages) == 2:
        chat_title = generate_chat_title(user_input, answer)
        update_session_title(sid, chat_title)
