import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_classic.chains import create_history_aware_retriever
from langchain_openai import ChatOpenAI
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

# Paperless URL for building clickable source links
paperless_url = os.getenv("PAPERLESS_URL", "http://localhost:8000")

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
    ("system", "Your name is HomeDoc. You are a helpful assistant that answers questions about the user's personal home documents (statements, forms, receipts, manuals, etc). Answer ONLY using the provided context. Be friendly and polite. Do not greet the user. Do not start your answer with phrases like 'Based on the provided context' or 'According to the context' — answer directly. Cite the document title where the answer was found. If the answer cannot be found in the context, say: \"I am unable to answer that question\". Finish the answer by suggesting follow up questions based on the content."),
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


def ask(question, chat_history_messages):
    # Use the history-aware retriever: it rewrites the follow-up using history,
    # then retrieves relevant chunks based on the rewritten question.
    retrieved_chunks = history_aware_retriever.invoke({
        "input": question,
        "chat_history": chat_history_messages,
    })

    context = ""
    sources = []  # will hold only the top (most relevant) source link
    for i, chunk in enumerate(retrieved_chunks):
        title = chunk.metadata.get("title", "?")
        paperless_id = chunk.metadata.get("paperless_id")
        context += f"[From {title}]\n{chunk.page_content}\n\n"
        # Only build a link for the first (most relevant) chunk
        if i == 0 and paperless_id:
            url = f"{paperless_url}/paperless/api/documents/{paperless_id}/preview/"
            sources.append({"title": title, "url": url})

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
    return response, sources


def ask_distill(question, chat_history_messages):
    # Stage 1: Distill the question to keywords for retrieval.
    distilled = distill_chain.invoke({"question": question}).strip()
    print(f"[distill] '{question}' -> '{distilled}'")  # debug to terminal logs

    # Stage 2: Retrieve using the distilled query (history-aware rewriter still
    # runs on top of it so follow-ups like "yes what about that one" work).
    retrieved_chunks = history_aware_retriever.invoke({
        "input": distilled,
        "chat_history": chat_history_messages,
    })

    context = ""
    sources = []  # will hold only the top (most relevant) source link
    for i, chunk in enumerate(retrieved_chunks):
        title = chunk.metadata.get("title", "?")
        paperless_id = chunk.metadata.get("paperless_id")
        context += f"[From {title}]\n{chunk.page_content}\n\n"
        if i == 0 and paperless_id:
            url = f"{paperless_url}/paperless/api/documents/{paperless_id}/preview/"
            sources.append({"title": title, "url": url})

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
    return response, sources, distilled


# ---------------------------------------------------------------------------
# Pipeline selector - switch between "standard" and "distill" retrieval.
#   "standard" -> ask()              (uses the user's raw question for retrieval)
#   "distill"  -> ask_distill()       (LLM distills to keywords for retrieval)
# ---------------------------------------------------------------------------
PIPELINE = "standard"

# Streamlit UI
st.title("HomeDoc - Home Documents Assistant")
st.caption(f"Pipeline: {PIPELINE}")
st.caption("Ask questions about your indexed personal documents (statements, forms, receipts, etc).")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Ask a question about your home documents..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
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
                # Show what the query was distilled to (helps you compare pipelines)
                st.caption(f"Distilled query: {distilled}")
            else:
                answer, sources = ask(user_input, chat_history_messages)
        st.markdown(answer)
        if sources:
            st.caption("Source:")
            for s in sources:
                st.markdown(f"- [{s['title']}]({s['url']})")

    st.session_state.messages.append({"role": "assistant", "content": answer})
