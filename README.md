# 🧠 NeuralDoc — RAG Chatbot with LangChain + OpenAI

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.2-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4-412991?style=for-the-badge&logo=openai&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-00A3E0?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)

**Chat with your documents using Retrieval-Augmented Generation**

[Demo](#demo) · [Features](#features) · [Quick Start](#quick-start) · [Architecture](#architecture) · [API Docs](#api-reference)

</div>

---

## 📌 Overview

**NeuralDoc** is a production-ready RAG (Retrieval-Augmented Generation) chatbot that lets you have intelligent conversations with your documents. Upload PDFs, Word docs, or text files and ask anything — the system retrieves the most relevant context and generates accurate, grounded answers using GPT.

Built with **LangChain**, **FAISS vector store**, **FastAPI**, and a sleek dark-themed UI.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📄 **Multi-format support** | PDF, DOCX, TXT document ingestion |
| 🔍 **MMR Retrieval** | Maximal Marginal Relevance for diverse, relevant context |
| 🧠 **Conversational memory** | 6-turn window memory for follow-up questions |
| 🤖 **Multi-model support** | GPT-3.5 Turbo, GPT-4, GPT-4 Turbo |
| 📊 **Source citations** | Every answer cites the source document & page |
| 🔄 **Multi-doc sessions** | Upload and query multiple documents simultaneously |
| 🎛️ **Adjustable parameters** | Temperature and model controls via UI |
| 🐳 **Docker ready** | One-command deployment |
| ⚡ **Async FastAPI** | High-performance async backend |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      User Interface                      │
│              (Dark-themed HTML/CSS/JS)                   │
└──────────────────────┬──────────────────────────────────┘
                       │ REST API
┌──────────────────────▼──────────────────────────────────┐
│                   FastAPI Backend                        │
│  ┌─────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │  Document   │  │   Session    │  │     Chat      │  │
│  │  Ingestion  │  │  Management  │  │   Endpoint    │  │
│  └──────┬──────┘  └──────────────┘  └───────┬───────┘  │
│         │                                    │           │
│  ┌──────▼──────────────────────────────────▼───────┐   │
│  │              LangChain RAG Pipeline               │   │
│  │  ┌──────────────┐    ┌──────────────────────┐   │   │
│  │  │ Text Splitter │    │ ConversationalChain   │   │   │
│  │  │ (1000 chars  │    │ + BufferWindowMemory  │   │   │
│  │  │  200 overlap)│    │ (k=6 turns)           │   │   │
│  │  └──────┬───────┘    └──────────┬───────────┘   │   │
│  │         │                       │                │   │
│  │  ┌──────▼───────┐   ┌──────────▼───────────┐   │   │
│  │  │  OpenAI      │   │   FAISS Vector Store  │   │   │
│  │  │  Embeddings  │──▶│   (MMR Retrieval)     │   │   │
│  │  └──────────────┘   └──────────────────────┘   │   │
│  └────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- OpenAI API key → [Get one here](https://platform.openai.com/api-keys)

### 1. Clone the repository

```bash
git clone https://github.com/YOURUSERNAME/neuraldoc-rag-chatbot.git
cd neuraldoc-rag-chatbot
```

### 2. Set up environment

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 3. Install dependencies

```bash
pip install -r backend/requirements.txt
```

### 4. Run the server

```bash
uvicorn backend.app:app --reload --port 8000
```

### 5. Open the app

Navigate to **http://localhost:8000** and start chatting with your documents!

---

### 🐳 Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or run directly
docker build -t neuraldoc .
docker run -p 8000:8000 -e OPENAI_API_KEY=your_key neuraldoc
```

---

## 📁 Project Structure

```
neuraldoc-rag-chatbot/
├── backend/
│   ├── app.py              # FastAPI app + RAG pipeline
│   └── requirements.txt    # Python dependencies
├── frontend/
│   └── index.html          # Dark-themed single-page UI
├── uploads/                # Temporary document storage
├── .env.example            # Environment variables template
├── Dockerfile              # Container configuration
├── docker-compose.yml      # Multi-container setup
└── README.md
```

---

## 🔌 API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/session/create` | POST | Create a new chat session |
| `/upload/{session_id}` | POST | Upload documents to a session |
| `/chat` | POST | Send a message and get a RAG response |
| `/session/{session_id}/documents` | GET | List uploaded documents |
| `/session/{session_id}` | DELETE | Delete session and cleanup |
| `/health` | GET | Health check |

### Example: Chat Request

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "your-session-id",
    "message": "What are the key findings in this document?",
    "model": "gpt-3.5-turbo",
    "temperature": 0.7
  }'
```

### Example: Chat Response

```json
{
  "answer": "The key findings include...",
  "sources": [
    {
      "file": "research_paper.pdf",
      "page": 3,
      "preview": "The study found that..."
    }
  ],
  "session_id": "abc-123"
}
```

---

## ⚙️ Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | required | Your OpenAI API key |
| Chunk size | 1000 | Text splitter chunk size |
| Chunk overlap | 200 | Text splitter overlap |
| Memory window | 6 | Conversation history turns |
| MMR k | 5 | Number of retrieved chunks |

---

## 🛠️ Tech Stack

- **Backend**: FastAPI, Python 3.11, Uvicorn
- **LLM Framework**: LangChain 0.2
- **LLM Provider**: OpenAI (GPT-3.5/4)
- **Embeddings**: OpenAI text-embedding-ada-002
- **Vector Store**: FAISS (in-memory)
- **Document Loaders**: PyPDF, Docx2txt, TextLoader
- **Memory**: ConversationBufferWindowMemory
- **Frontend**: Vanilla HTML/CSS/JS (zero dependencies)
- **Deployment**: Docker, Docker Compose

---

## 📈 How RAG Works

```
1. INGESTION
   Document → Text Splitter → Chunks → OpenAI Embeddings → FAISS Index

2. RETRIEVAL
   User Query → Embedding → MMR Search → Top-K Relevant Chunks

3. GENERATION
   Query + Retrieved Context + Chat History → GPT → Grounded Answer + Sources
```

---

## 🔮 Roadmap

- [ ] Streaming responses (SSE)
- [ ] Persistent vector store (ChromaDB / Pinecone)
- [ ] Multi-user authentication
- [ ] URL scraping support
- [ ] Export chat history
- [ ] Fine-tuning support

---

## 🤝 Contributing

Contributions welcome! Please open an issue first to discuss your ideas.

1. Fork the repo
2. Create your branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👨‍💻 Author

**Ali Zain** — Data Scientist & AI Engineer

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0077B5?style=flat-square&logo=linkedin)]([https://linkedin.com/in/yourprofile](https://www.linkedin.com/in/ali-zain-501992128/))
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?style=flat-square&logo=github)]([https://github.com/YOURUSERNAME](https://github.com/iamAlizain))

---

<div align="center">
  <sub>⭐ If this project helped you, please give it a star!</sub>
</div>
