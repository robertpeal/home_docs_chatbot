import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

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

prompt = ChatPromptTemplate.from_messages([
    ("system", "Your name is HomeDoc. You are a helpful assistant that answers questions about the user's personal home documents (statements, forms, receipts, manuals, etc). Answer ONLY using the provided context. Be friendly and polite. Do not greet the user. Do not start your answer with phrases like 'Based on the provided context' or 'According to the context' — answer directly. Cite the page number and source filename where the answer was found. If the answer cannot be found in the context, say: \"I am unable to answer that question\". Finish the answer by suggesting follow up questions based on the content."),
    ("system", "Chat History: {chat_history}"),
    ("human", "Context: {context}\n\nQuestion: {question}"),
])

chain = prompt | llm | StrOutputParser()


def ask(question, chat_history=""):
    retrieved_chunks = retriever.invoke(question)

    context = ""
    for chunk in retrieved_chunks:
        page = chunk.metadata.get("page_label", "?")
        source = chunk.metadata.get("source", "?")
        context += f"[Page {page} from {source}]\n{chunk.page_content}\n\n"

    response = chain.invoke({
        "context": context,
        "chat_history": chat_history,
        "question": question,
    })
    return response


# Streamlit UI
st.title("HomeDoc - Home Documents Assistant")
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

    chat_history = ""
    for m in st.session_state.messages:
        if m["role"] == "user":
            chat_history += f"User: {m['content']}\n"
        else:
            chat_history += f"Assistant: {m['content']}\n"

    with st.chat_message("assistant"):
        with st.spinner("HomeDoc is thinking..."):
            answer = ask(user_input, chat_history)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})