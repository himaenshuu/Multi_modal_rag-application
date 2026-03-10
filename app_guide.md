# 📘 Vortex AI — Comprehensive Application & Architecture Guide

> **A detailed technical guide explaining the inner workings, data flow, modality parsers, and system architecture of the Vortex AI Multimodal RAG Platform.**

---

## 1. System Overview

**Vortex AI** is an enterprise-grade multimodal Retrieval-Augmented Generation (RAG) platform that processes disparate document types (PDFs, research papers, web pages, code files, spreadsheets, and images) and enables conversational intelligence with interactive, verifiable citation badges (`[1]`, `[2]`).

---

## 2. Core Architecture & Component Roles

```
┌─────────────────────────────────────────────────────────────┐
│                    Next.js 16 App Router                   │
│   (Source Panel  │  Streaming Copilot  │  Context Inspector)│
└──────────────────────────────┬──────────────────────────────┘
                               │ HTTP / SSE Stream
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI API Gateway                     │
│  - JWT Bearer Authentication & Multi-Tenant Scoping        │
│  - S3 Presigned URL Token Generator                         │
│  - Redis Stream Server-Sent Events (SSE) Proxy              │
└──────────────┬───────────────────────────────┬──────────────┘
               │ Dispatch                      │ Retrieve / Query
               ▼                               ▼
┌──────────────────────────────┐ ┌────────────────────────────┐
│   Sandboxed Celery Workers   │ │  Agentic Retrieval Pipeline│
│ - Modality Chunking & Parsers│ │ - Query Rewrite (Gemini)   │
│ - 768-D Gemini Embeddings    │ │ - Vector Search (Qdrant)   │
│ - Qdrant Vector Upserts      │ │ - Cross-Encoder Reranker   │
└──────────────┬───────────────┘ └─────────────┬──────────────┘
               │                               │
               ▼                               ▼
┌─────────────────────────────────────────────────────────────┐
│                       Data Storage Layer                    │
│  - Qdrant Cloud: 768-D Cosine Vectors (user_id partitioned) │
│  - PostgreSQL: Relational Metadata (Users, Documents, Jobs) │
│  - AWS S3: Raw Binary Document Storage                      │
│  - Redis: Distributed Broker & Event Streaming              │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Step-by-Step Execution Workflow

### Stage 1: Zero-Bottleneck Direct Upload
1. Client requests an upload ticket from `/api/documents/upload-url`.
2. FastAPI generates a cryptographically signed **AWS S3 Presigned PUT URL** (`boto3`) scoped to `users/{user_id}/docs/{doc_id}/{sanitized_filename}`.
3. Client streams the binary payload directly from browser to AWS S3.
4. Client signals upload completion to `/api/documents/complete-upload`, triggering the background ingestion job.

### Stage 2: Asynchronous Sandboxed Ingestion
1. Celery worker receives the job payload from Redis.
2. Ingestion worker pulls the file from S3 and invokes modality-specific parsers:
   - **PDF**: Paragraph-aware text extraction.
   - **Research Paper**: Grobid TEI/XML parser extracting Abstract, Methods, Results, Citations.
   - **Web URL**: SSRF-hardened DOM parsing with private IP rejection.
   - **Image / Diagram**: Gemini 2.5 Flash Multimodal Vision OCR.
   - **Code**: AST syntax-aware function and class chunker.
   - **Spreadsheet/CSV**: Row-batching with automated markdown table header injection.
3. Chunks are converted into 768-dimensional vectors using Google `text-embedding-004` in batches.
4. Vectors are upserted to **Qdrant** with indexed `user_id` payloads.
5. Ingestion timeline emits `Complete` event via Redis Streams.

### Stage 3: Hybrid Retrieval & Citation-Grounded Generation
1. User submits query in Copilot chat.
2. Orchestrator expands query variants using Gemini 2.5 Flash.
3. Top candidate chunks are retrieved from Qdrant with `user_id` payload match conditions.
4. Local cross-encoder neural model (`ms-marco-MiniLM-L-6-v2`) reranks candidate chunks.
5. Context chunks are formatted with strict numerical identifiers `[1]`, `[2]`.
6. Gemini 2.5 Flash streams response tokens via Redis Streams to the Next.js frontend over Server-Sent Events (SSE).

---

## 4. Multi-Tenant Security & Isolation

- **Payload Indexing in Qdrant**: Every vector contains an indexed `user_id` attribute. All vector searches enforce a boolean `must` condition: `user_id == current_user.id`.
- **SSRF Defense**: URL ingestion resolves DNS hostnames and verifies they do not fall within private/reserved/loopback subnets.
- **Worker Sandboxing**: Celery worker containers run with `read_only: true`, non-root execution (`USER 1000:1000`), and isolated `tmpfs` mounts.

---

## 5. Technology Matrix

| Layer | Component | Version / Spec |
|---|---|---|
| Frontend | Next.js App Router | Next.js 16 (Turbopack, React 19) |
| Styling | Tailwind CSS | Tailwind CSS v4.3+ |
| Monorepo | Turborepo | Turbo 2.x |
| Backend API | FastAPI | Python 3.12+ (Async ASGI) |
| ORM / Database | SQLAlchemy 2.0 | PostgreSQL / Neon Serverless |
| Distributed Queue | Celery + Redis | Redis 7 |
| Vector Store | Qdrant Cloud | 768-D Dense Vector Space (Cosine) |
| AI Generation | Google Gemini | Gemini 2.5 Flash |
| Embeddings | Google GenAI | `text-embedding-004` |
| Reranker | Sentence-Transformers | `ms-marco-MiniLM-L-6-v2` |
| Object Storage | AWS S3 | Presigned Direct Upload |

---

*Author: Himanshu Raj (<https://github.com/himaenshuu>)*  
*License: MIT*
