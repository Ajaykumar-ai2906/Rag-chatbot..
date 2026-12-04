# 🤖 AI Incident RAG Copilot

An enterprise-grade **Retrieval-Augmented Generation (RAG)** application built with **Streamlit**, **LangChain**, and **Google Gemini LLM**. Upload any Incident PDF report and ask natural language questions to receive instant, context-grounded answers with exact page references.

---

## 🌟 Key Features

- **⚡ Zero-Disk In-Memory Processing**: PDF byte streams are parsed directly in RAM (`pypdf` + `io.BytesIO`), eliminating OS file-locking overhead.
- **🔍 Semantic Vector Search**: Text chunked via `RecursiveCharacterTextSplitter` and embedded using HuggingFace's `all-MiniLM-L6-v2`.
- **🛡️ Fault-Tolerant Dynamic Model Discovery**: Queries Google Gemini API dynamically to automatically select available models, completely preventing 404 errors.
- **🎯 Zero-Hallucination Guardrails**: Prompts strictly enforce context-only answers to ensure accuracy.
- **📄 Transparency & Traceability**: Expandable UI component displays exact PDF page chunks referenced to generate each answer.

---

## 📐 Architecture & Data Flow

```mermaid
graph TD
    classDef input fill:#E3F2FD,stroke:#1976D2,stroke-width:2px,color:#000000;
    classDef process fill:#F3E5F5,stroke:#7B1FA2,stroke-width:2px,color:#000000;
    classDef storage fill:#FFF3E0,stroke:#f57c00,stroke-width:2px,color:#000000;
    classDef llm fill:#E8F5E9,stroke:#388E3C,stroke-width:2px,color:#000000;
    classDef output fill:#E0F2F1,stroke:#00796B,stroke-width:2px,color:#000000;

    subgraph Indexing ["Phase 1: In-Memory Indexing"]
        A["📄 PDF File Upload"]:::input --> B["🧹 Parse Bytes in RAM (pypdf + BytesIO)"]:::process
        B --> C["✂️ Chunk Text (1000 size / 200 overlap)"]:::process
        C --> D["🔤 Embed Vectors (all-MiniLM-L6-v2)"]:::process
        D --> E[("💾 InMemoryVectorStore")]:::storage
    end

    subgraph RAG ["Phase 2: RAG & LLM Generation"]
        F["❓ User Question"]:::input --> G["🔍 Cosine Similarity Search (Top 4 Chunks)"]:::process
        E -->|Retrieve Context| G
        G --> H["📝 Construct Context-Augmented Prompt"]:::process
        H --> I["🤖 Dynamic Model Discovery"]:::process
        I --> J["⚡ Gemini 1.5 Flash Inference"]:::llm
        J --> K["💡 Accurate Answer Output"]:::output
    end
```

---

## 🛠️ Tech Stack

- **Frontend / UI**: Streamlit
- **LLM**: Google Gemini (`gemini-1.5-flash`)
- **Embeddings**: HuggingFace (`all-MiniLM-L6-v2`)
- **Orchestration / RAG**: LangChain Core & Text Splitters
- **Vector Database**: `InMemoryVectorStore`
- **PDF Parser**: `pypdf`

---

## 🚀 Quick Start Guide

### 1. Clone Repository
```bash
git clone https://github.com/GautamDsa/AI-Incident-RAG-Copilot.git
cd AI-Incident-RAG-Copilot
```

### 2. Create & Activate Virtual Environment
```bash
python -m venv venv
# On Windows
.\\venv\\Scripts\\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run Application
```bash
python -m streamlit run app.py
```
