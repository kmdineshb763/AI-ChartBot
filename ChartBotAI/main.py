import os
from uuid import uuid4
from dotenv import load_dotenv
import streamlit as st

# LangChain
from langchain_google_genai import GoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader

# ------------------- CONFIG -------------------
DB_DIR = "./db/my_docs"
DATA_DIR = "./data/uploads"

load_dotenv()

st.set_page_config(page_title="Chat with PDF", layout="wide")

# ✅ CRITICAL FIX (SESSION STATE)
if "messages" not in st.session_state:
    st.session_state["messages"] = []

st.title("💬 Chat with your PDF (RAG Chatbot)")

os.makedirs(DB_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ------------------- LLM -------------------
llm = GoogleGenerativeAI(
    model="gemini-1.5-flash",   # ✅ stable
    temperature=0.7
)

# ------------------- EMBEDDINGS -------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ------------------- FILE UPLOAD -------------------
uploaded_files = st.file_uploader(
    "📄 Upload PDF(s)",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    for file in uploaded_files:
        path = os.path.join(DATA_DIR, file.name)
        with open(path, "wb") as f:
            f.write(file.getbuffer())
    st.success("✅ Files uploaded")

# ------------------- EMBED BUTTON -------------------
if st.button("📥 Embed Documents"):
    all_docs = []

    for file in os.listdir(DATA_DIR):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(DATA_DIR, file))
            docs = loader.load()

            st.write(f"📄 {file} → {len(docs)} pages loaded")

            all_docs.extend(docs)

    if not all_docs:
        st.error("❌ No PDF content found")
        st.stop()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    split_docs = splitter.split_documents(all_docs)

    if not split_docs:
        st.error("❌ Chunking failed")
        st.stop()

    st.write(f"✅ {len(split_docs)} chunks created")

    ids = [str(uuid4()) for _ in split_docs]

    vector_store = Chroma(
        collection_name="my_docs",
        embedding_function=embeddings,
        persist_directory=DB_DIR
    )

    vector_store.add_documents(split_docs, ids=ids)
    vector_store.persist()

    st.success("✅ Embedding completed!")

# ------------------- RETRIEVER -------------------
def get_retriever():
    vector_store = Chroma(
        collection_name="my_docs",
        embedding_function=embeddings,
        persist_directory=DB_DIR
    )
    return vector_store.as_retriever(search_kwargs={"k": 3})

# ------------------- PROMPT -------------------
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the given context."),
    ("human", """Context:
{context}

Chat History:
{history}

Question: {input}
""")
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def format_history(messages):
    return "\n".join([
        f"{m['role']}: {m['content']}" for m in messages
    ])

# ------------------- CHAT UI -------------------
st.subheader("💬 Chat")

# show messages
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# input
user_input = st.chat_input("Ask question...")

if user_input:
    st.session_state["messages"].append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    try:
        retriever = get_retriever()

        rag_chain = (
            {
                "context": retriever | format_docs,
                "input": RunnablePassthrough(),
                "history": lambda _: format_history(st.session_state["messages"])
            }
            | prompt
            | llm
        )

        response = rag_chain.invoke(user_input)

        st.session_state["messages"].append({
            "role": "assistant",
            "content": response
        })

        with st.chat_message("assistant"):
            st.markdown(response)

    except Exception as e:
        st.error(f"❌ Error: {e}")