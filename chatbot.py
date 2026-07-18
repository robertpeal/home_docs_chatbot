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
from dotenv import load_dotenv
load_dotenv()
print('finished importing')

# LLM Settings
provider = os.getenv("PROVIDER")
provider = provider.upper()


if provider == "OLLAMA":
    llm = ChatOllama(model=os.getenv("OLLAMA_CHAT_MODEL"), base_url=os.getenv("OLLAMA_URL"))
    embeddings = OllamaEmbeddings(model=os.getenv("OLLAMA_EMBEDDING_MODEL"), base_url=os.getenv("OLLAMA_URL"))
    embed_db = "appliance_knowledge_db_ollama"
elif provider == "OPENAI":
    llm = ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL"), api_key=os.getenv("OPENAI_API_KEY"))
    embeddings = OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"), api_key=os.getenv("OPENAI_API_KEY"))
    embed_db = "appliance_knowledge_db_openai"
else:
    raise ValueError(f"Unknown provider: {provider}")



# Vector database embeddings. Check first if database exists and load else create
if Path(embed_db + "/index.faiss").is_file():
    vector_db = FAISS.load_local(
    embed_db,
    embeddings,
    allow_dangerous_deserialization= True
    )
    print("database loaded from disk")
else:
    pages = []
    files = glob.glob("rag_data/*.pdf")
    print("Loading Pages")
    for file in files:
        loader = PyPDFLoader(file)
        page = loader.load()
        pages.extend(page)
        
    print("pages loaded")
    splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
    )
    print("Creating Vector Database")
    chunks = splitter.split_documents(pages)

    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local(embed_db)
    print("database created")
    len(chunks)




retriever = vector_db.as_retriever(search_kwargs={"k": 5}) 

prompt = ChatPromptTemplate.from_messages([
    ("system", "Your name is Gary. You are a support specialist for GE Washer and Dryers. Answer ONLY using the provided context. Be friendly and polite. Do not greet the user. Do not start your answer with phrases like Based on the provided context or According to the context — answer directly. Cite pagenumber where answer was found. If the answer cannot be found in the context, say: \"I am unable to answer that question\". Finish the answer by suggesting follow up questions based on the content"),
    ("system", "Chat History: {chat_history}"),
    ("human", "Context: {context}\n\nQuestion: {question}"),
])

chain = prompt | llm | StrOutputParser()


def ask(question, chat_history=""):  
    retrieved_chunks = retriever.invoke(
    question
    )

    context = ""
    
    for chunk in retrieved_chunks:
        page = chunk.metadata.get("page_label", "?")
        context += page + chunk.page_content + "\n\n"   


    response = chain.invoke({
        "context": context,
        "chat_history": chat_history,
        "question": question,
    })
    return response

chat_history = ""

print("\n")
print("Hello! I'm Gary, your GE Washer and Dryer support specialist. How can I help you today?\n")

while True:
    question = input("Question: ")
    if question.lower() == "exit":
        break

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
