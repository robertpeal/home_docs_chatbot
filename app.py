import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
import os
import glob
from pathlib import Path

# LLM Settings
provider = "ollama"  # or "openai"

if provider == "ollama":
    llm = ChatOllama(model="glm-5.2:cloud", base_url="http://localhost:11434")
    embeddings = OllamaEmbeddings(model="bge-m3", base_url="http://localhost:11434")
    embed_db = "appliance_knowledge_db_ollama"
elif provider == "openai":
    llm = ChatOpenAI(model="gpt-4o", api_key=os.getenv("OPENAI_API_KEY"))
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=os.getenv("OPENAI_API_KEY"))
    embed_db = "appliance_knowledge_db_openai"
else:
    raise ValueError(f"Unknown provider: {provider}")

# Vector database - load if exists, else create
if Path(embed_db + "/index.faiss").is_file():
    vector_db = FAISS.load_local(
        embed_db,
        embeddings,
        allow_dangerous_deserialization=True
    )
else:
    pages = []
    files = glob.glob("rag_data/*.pdf")
    for file in files:
        loader = PyPDFLoader(file)
        pages.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(pages)
    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local(embed_db)

retriever = vector_db.as_retriever(search_kwargs={"k": 5})

prompt = ChatPromptTemplate.from_messages([
    ("system", "Your name is Gary. You are a support specialist for GE Washer and Dryers. Answer ONLY using the provided context. Be friendly and polite. Do not greet the user. Do not start your answer with phrases like Based on the provided context or According to the context — answer directly. Cite page number where answer was found. If the answer cannot be found in the context, say: \"I am unable to answer that question\". Finish the answer by suggesting follow up questions based on the content"),
    ("system", "Chat History: {chat_history}"),
    ("human", "Context: {context}\n\nQuestion: {question}"),
])

chain = prompt | llm | StrOutputParser()


def ask(question, chat_history=""):
    retrieved_chunks = retriever.invoke(question)

    context = ""
    for chunk in retrieved_chunks:
        page = chunk.metadata.get("page_label", "?")
        context += f"[Page {page}]\n{chunk.page_content}\n\n"

    response = chain.invoke({
        "context": context,
        "chat_history": chat_history,
        "question": question,
    })
    return response


# Streamlit UI
st.title("Gary - GE Washer & Dryer Support Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Ask a question about your GE washer or dryer..."):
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
        with st.spinner("Gary is thinking..."):
            answer = ask(user_input, chat_history)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})