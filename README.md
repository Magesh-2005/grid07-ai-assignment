# Grid07 AI Engineering Assignment

## Project Overview

This project implements the core AI cognitive loop for the Grid07 platform.

The project contains:

1. Vector-Based Persona Routing
2. LangGraph Autonomous Content Engine
3. Deep Thread RAG Defense System

---

# Tech Stack

- Python
- LangChain
- LangGraph
- ChromaDB
- Sentence Transformers
- Groq API

---

# Phase 1 — Vector Persona Router

Implemented vector similarity routing using:

- Sentence embeddings
- ChromaDB vector database
- Semantic similarity matching

The system routes posts to relevant AI bot personas.

---

# Phase 2 — LangGraph Autonomous Content Engine

Implemented a LangGraph workflow with:

1. Decide Search Node
2. Web Search Node
3. Draft Post Node

The workflow:
- selects a topic
- gathers mock search context
- generates an opinionated social media post

Output is returned in strict JSON format.

---

# Phase 3 — Deep Thread RAG Defense

Implemented a RAG-style defense system that:

- understands conversation context
- maintains bot persona
- blocks prompt injection attempts

Security defense includes:
- system-level instruction hierarchy
- malicious instruction rejection
- persona preservation

---

# How to Run

## Phase 1

```bash
python phase1_router.py
```

## Phase 2

```bash
python phase2_langgraph.py
```

## Phase 3

```bash
python phase3_rag.py
```

---

# Environment Variables

Create `.env`

Example:

```env
GROQ_API_KEY=your_api_key_here
```