from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
print('finished importing')

# LLM Settings
provider = os.getenv("PROVIDER")
provider = provider.upper()


# Embeddings MUST match what the watcher used (Ollama bge-m3).
# We use Ollama for embeddings regardless of which LLM provider is set,
# because that's what built the documents_db vector DB.
embeddings = OllamaEmbeddings(
    model=os.getenv("OLLAMA_EMBEDDING_MODEL"),
    base_url=os.getenv("OLLAMA_URL"),
)
embed_db = "documents_db"

# LLM for generating answers - can be Ollama or OpenAI depending on PROVIDER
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
    print("database loaded from disk")
else:
    raise FileNotFoundError(
        f"Vector DB not found at {embed_db}/index.faiss. "
        "Run watcher.py first to build it."
    )

retriever = vector_db.as_retriever(search_kwargs={"k": 5})

prompt = ChatPromptTemplate.from_messages([
    ("system", "Your name is HomeDoc. You are a helpful assistant that answers questions about the user's personal home documents (statements, forms, receipts, manuals, etc). Answer ONLY using the provided context. Be friendly and polite. Do not greet the user. Do not start your answer with phrases like 'Based on the provided context' or 'According to the context' — answer directly. Cite the page number where the answer was found. If the answer cannot be found in the context, say: \"I am unable to answer that question\". Finish the answer by suggesting follow up questions based on the content."),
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

chat_history = ""

print("\n")
print("Hello! I'm HomeDoc, your home documents assistant. Ask me anything about your indexed documents.\n")
print("Type 'exit' to quit.\n")

while True:
    question = input("Question: ")
    if question.lower() == "exit":
        break
    if not question.strip():
        continue

    answer = ask(question, chat_history)

    chat_history += f"""
    User: {question}
    Assistant: {answer}
    """

    print("\n")
    print("=" * 80)
    print("\n")
    print(answer)
    print("\n")
    print("=" * 80)
    print("\n")