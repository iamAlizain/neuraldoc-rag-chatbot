import os
import time
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, Docx2txtLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
from langchain.schema import Document

import tempfile
import shutil

# ─── App Setup ────────────────────────────────────────────────────────────────

app = FastAPI(title="RAG Chatbot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount frontend
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")

# ─── State ────────────────────────────────────────────────────────────────────

sessions = {}        # session_id -> ConversationalRetrievalChain
vectorstores = {}    # session_id -> FAISS
doc_metadata = {}    # session_id -> list of doc info dicts

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# ─── Models ───────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str
    message: str
    model: Optional[str] = "gpt-3.5-turbo"
    temperature: Optional[float] = 0.7

class ChatResponse(BaseModel):
    answer: str
    sources: List[dict]
    session_id: str
    tokens_used: Optional[int] = None

class SessionResponse(BaseModel):
    session_id: str
    message: str

# ─── Prompt Template ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert AI assistant with deep knowledge derived from the provided documents.
Your role is to provide accurate, insightful, and well-structured answers based on the context below.

Guidelines:
- Answer based primarily on the provided context
- If the answer isn't in the context, say so honestly and offer general knowledge if helpful
- Be concise yet comprehensive
- Format answers clearly with bullet points or numbered lists when appropriate
- Always cite the source document when referencing specific information

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Provide a detailed, accurate answer:"""

QA_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template=SYSTEM_PROMPT
)

# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_document(file_path: str, filename: str) -> List[Document]:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    elif ext in [".docx", ".doc"]:
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader.load()

def build_vectorstore(documents: List[Document]) -> FAISS:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
    return FAISS.from_documents(chunks, embeddings)

def build_chain(vectorstore: FAISS, model: str, temperature: float) -> ConversationalRetrievalChain:
    llm = ChatOpenAI(
        model_name=model,
        temperature=temperature,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        max_tokens=1500
    )
    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
        k=6
    )
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 10}
    )
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        verbose=False
    )

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    index = frontend_path / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "RAG Chatbot API is running", "docs": "/docs"}

@app.post("/session/create", response_model=SessionResponse)
async def create_session():
    session_id = str(uuid.uuid4())
    sessions[session_id] = None
    vectorstores[session_id] = None
    doc_metadata[session_id] = []
    return SessionResponse(session_id=session_id, message="Session created successfully")

@app.post("/upload/{session_id}")
async def upload_documents(session_id: str, files: List[UploadFile] = File(...)):
    if session_id not in sessions:
        sessions[session_id] = None
        vectorstores[session_id] = None
        doc_metadata[session_id] = []

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not configured")

    all_docs = []
    uploaded = []

    try:
        for file in files:
            allowed = [".pdf", ".txt", ".docx", ".doc"]
            if not any(file.filename.endswith(ext) for ext in allowed):
                raise HTTPException(status_code=400, detail=f"Unsupported file type: {file.filename}")

            tmp_path = UPLOAD_DIR / f"{session_id}_{file.filename}"
            with open(tmp_path, "wb") as f:
                shutil.copyfileobj(file.file, f)

            try:
                docs = load_document(str(tmp_path), file.filename)
            except Exception as e:
                raise HTTPException(status_code=422, detail=f"Failed to parse '{file.filename}': {str(e)}")

            for doc in docs:
                doc.metadata["source_file"] = file.filename

            all_docs.extend(docs)
            size = tmp_path.stat().st_size
            uploaded.append({
                "filename": file.filename,
                "pages": len(docs),
                "size_kb": round(size / 1024, 1)
            })

        # Build or update vectorstore
        try:
            if vectorstores[session_id] is None:
                vectorstores[session_id] = build_vectorstore(all_docs)
            else:
                new_vs = build_vectorstore(all_docs)
                vectorstores[session_id].merge_from(new_vs)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to build vector index: {str(e)}")

        doc_metadata[session_id].extend(uploaded)
        sessions[session_id] = None  # Reset chain to pick up new docs

        return {
            "message": f"Successfully processed {len(files)} document(s)",
            "documents": uploaded,
            "total_docs": len(doc_metadata[session_id])
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error during upload: {str(e)}")

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if request.session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    if vectorstores.get(request.session_id) is None:
        raise HTTPException(status_code=400, detail="No documents uploaded yet. Please upload documents first.")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not configured")

    # Build chain if not exists
    if sessions[request.session_id] is None:
        sessions[request.session_id] = build_chain(
            vectorstores[request.session_id],
            request.model,
            request.temperature
        )

    chain = sessions[request.session_id]
    result = chain({"question": request.message})

    # Extract unique sources
    sources = []
    seen = set()
    for doc in result.get("source_documents", []):
        src = doc.metadata.get("source_file", "Document")
        page = doc.metadata.get("page", "")
        key = f"{src}_{page}"
        if key not in seen:
            seen.add(key)
            sources.append({
                "file": src,
                "page": page,
                "preview": doc.page_content[:150] + "..."
            })

    return ChatResponse(
        answer=result["answer"],
        sources=sources[:3],
        session_id=request.session_id
    )

@app.get("/session/{session_id}/documents")
async def get_documents(session_id: str):
    if session_id not in doc_metadata:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"documents": doc_metadata[session_id]}

@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    for store in [sessions, vectorstores, doc_metadata]:
        store.pop(session_id, None)
    return {"message": "Session deleted"}

@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": time.time()}
