# QuickChat

### AI Research & Document Assistant

<p align="center">
  A streaming AI assistant that searches the web, performs calculations, and answers questions across your PDFs.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Agents-LangChain-1C3C3C?logo=langchain&logoColor=white" alt="LangChain">
  <img src="https://img.shields.io/badge/LLM-Groq-F55036" alt="Groq">
</p>

---

## Overview

QuickChat is a tool-using Q&A assistant built with Streamlit and LangChain. It combines a Groq-hosted language model with web search, a calculator, and retrieval over PDFs stored in a local persistent Chroma vector database.

## Features

- **Streaming answers** — responses appear as the model generates them.
- **Web search** — looks up current information with Serper.
- **Calculator tool** — handles addition, subtraction, multiplication, and division.
- **PDF question answering** — searches PDFs in a local persistent Chroma vector database using sentence embeddings.
- **Source-aware answers** — retrieved PDF passages include the filename and page number.
- **Conversation memory** — keeps the conversation going and saves chat history locally.

## How it works

```mermaid
flowchart LR
    U[Your question] --> A[LangChain agent]
    A <--> G[Groq language model]
    A --> W[Google Search via Serper]
    A --> C[Calculator]
    P[Uploaded PDFs] --> X[Extract and split text]
    X --> E[Sentence Transformers embeddings]
    E --> R[(Persistent Chroma vector store)]
    R --> A
    A --> S[Streamed answer]
```

## Project structure

```text
.
├── app.py
├── quickchat/
│   ├── agent.py
│   ├── pdf_search.py
│   ├── storage.py
│   └── tools.py
├── requirements.txt
└── .env.example
```

## Run locally

### 1. Create and activate a virtual environment

```powershell
git clone https://github.com/SahVG30/qna_chatbot.git
cd qna_chatbot
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Add API keys

Copy `.env.example` to `.env`, then add your keys:

```env
GROQ_API_KEY=your_groq_api_key
SERPER_API_KEY=your_serper_api_key
```

Create keys at [Groq Console](https://console.groq.com/keys) and [Serper](https://serper.dev/).

### 4. Start QuickChat

```powershell
streamlit run app.py
```

## Ask questions about PDFs

1. Upload one or more text-based PDF files in the sidebar.
2. Ask a question about their contents.
3. QuickChat embeds document chunks locally, stores them in `data/chroma`, finds the three closest passages, and gives them to the agent with their page details. Indexed PDFs remain available after restarting the app, even when you do not upload them again. Re-uploading a PDF replaces stored chunks for that filename.

The embedding model downloads the first time you upload a PDF. Scanned PDFs need OCR before they can be searched.

## Data and privacy

- PDF chunks and embeddings are stored locally in `data/chroma` and persist across app restarts. Indexed PDFs remain searchable without uploading them again. The local database is excluded from Git.
- Chat messages are saved locally in `chat_history.json`.
- API keys belong in `.env`. The real `.env` and chat history file are excluded from Git.

Re-uploading a PDF replaces stored chunks for that filename, so updates do not leave old passages in the index.
