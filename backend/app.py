import os
import traceback
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_ollama import OllamaEmbeddings
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ─────────────────────────────
# Setup
# ─────────────────────────────
load_dotenv()
app = Flask(__name__)
CORS(app)

PDF_FOLDER = "data"
DB_PATH = "data"

# ─────────────────────────────
# Load & chunk documents (ONCE)
# ─────────────────────────────
documents = []

for file in os.listdir(PDF_FOLDER):
    if file.lower().endswith(".pdf"):
        pdf_path = os.path.join(PDF_FOLDER, file)
        loader = PyPDFLoader(pdf_path)
        documents.extend(loader.load())

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

# ─────────────────────────────
# Embeddings (Ollama)
# ─────────────────────────────
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434"
)

# ─────────────────────────────
# FAISS (create if missing)
# ─────────────────────────────
if not os.path.exists(os.path.join(DB_PATH, "index.faiss")):
    vectorstore = FAISS.from_documents(chunks, embeddings)
    os.makedirs(DB_PATH, exist_ok=True)
    vectorstore.save_local(DB_PATH)

db = FAISS.load_local(
    DB_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever(search_kwargs={"k": 4})

# ─────────────────────────────
# Helper
# ─────────────────────────────
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ─────────────────────────────
# Prompt (UNCHANGED)
# ─────────────────────────────
template = """
You are a legal expert assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.
Use three sentences maximum and keep the answer concise.

Question: {question}

Context:
{context}

Answer:
"""
prompt = ChatPromptTemplate.from_template(template)

# ─────────────────────────────
# Chat LLM (Groq)
# ─────────────────────────────
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# ─────────────────────────────
# RAG chain (UNCHANGED LOGIC)
# ─────────────────────────────
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# ─────────────────────────────
# API
# ─────────────────────────────
@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(force=True)
        question = data.get("question", "").strip()
        if not question:
            return jsonify({"error": "Empty question"}), 400
        
        # Get docs first for sources
        docs = retriever.invoke(question)
        context = format_docs(docs)
        
        # Invoke chain with context
        response = (
            {"context": lambda _: context, "question": lambda _: question}
            | prompt
            | llm
            | StrOutputParser()
        ).invoke({})
        
        sources = [
            {"page": doc.metadata.get("page", "N/A"), "source": doc.metadata.get("source", "Unknown")}
            for doc in docs if doc.metadata
        ]
        
        return jsonify({
            "answer": response,
            "sources": sources[:3]  # Limit to top 3
        })
    except Exception:
        print("BACKEND ERROR:")
        traceback.print_exc()
        return jsonify({"error": "Backend failure"}), 500



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)