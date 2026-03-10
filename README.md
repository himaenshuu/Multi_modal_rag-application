# 🌀 Vortex AI — Enterprise Multimodal Agentic RAG Platform

<div align="center">

![Next.js 16](https://img.shields.io/badge/Next.js%2016-Turbopack-black?style=for-the-badge&logo=next.js)
![FastAPI](https://img.shields.io/badge/FastAPI-Python%203.12-009688?style=for-the-badge&logo=fastapi)
![AWS](https://img.shields.io/badge/AWS-S3%20%7C%20ECS%20Fargate-FF9900?style=for-the-badge&logo=amazon-aws&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Gemini%202.5%20Flash-LLM%20%26%20Embeddings-4285F4?style=for-the-badge&logo=google)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Database-DC2626?style=for-the-badge&logo=qdrant)
![Celery](https://img.shields.io/badge/Celery-Distributed%20Workers-37814A?style=for-the-badge&logo=celery)
![Docker](https://img.shields.io/badge/Docker-Sandboxed%20Containers-2496ED?style=for-the-badge&logo=docker)
![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?style=for-the-badge&logo=typescript)

**A production-grade, distributed AI copilot designed for sub-second, citation-grounded intelligence across PDFs, research papers, web pages, codebases, datasets, and technical diagrams.**

</div>

---

## 🌟 Architectural Showcase

![Vortex AI Platform Architecture](docs/images/vortex_architecture.jpg)

---

## 🎯 Executive Overview & Engineering Vision

Traditional Retrieval-Augmented Generation (RAG) applications are often built as fragile, single-threaded prototypes. While suitable for basic demos, they catastrophically fail under production requirements: vectors are held ephemerally in RAM, long-running document parsing blocks HTTP requests, tenant data leaks across unpartitioned vector collections, and answers lack verifiable source attribution.

**Vortex AI re-engineers multimodal search from first principles into a resilient, cloud-native microservices platform.**

### Key Engineering Accomplishments

- **AWS S3 Direct Presigned Architecture**: Zero-server-bottleneck file ingestion allowing client browsers to stream large raw documents directly to AWS S3 buckets using short-lived cryptographically signed PUT URLs.
- **Zero-Block Async Ingestion**: Heavy document parsing, OCR, and embedding pipelines run asynchronously on distributed, sandboxed Celery workers with real-time Server-Sent Events (SSE) telemetry.
- **Tenant-Isolated Vector Topology**: Enforces strict mathematical multi-tenancy in Qdrant Cloud via indexed `user_id` payload filters—preventing cross-tenant context bleeding.
- **Cross-Encoder Neural Reranking**: Combines dense vector similarity with local cross-encoder models (`ms-marco-MiniLM-L-6-v2`) to eliminate semantic drift and hallucinated citations.
- **Sub-Second Streaming Inference**: Integrates Google Gemini 2.5 Flash over asynchronous Redis Streams, providing word-by-word token streaming with interactive, clickable citation tags (`[1]`, `[2]`).
- **Defensive Container Sandboxing**: Document ingestion runs inside locked-down Docker containers with read-only root filesystems, non-root execution (`USER 1000:1000`), resource caps, and DNS-level SSRF guards.

---

## 🔬 Multimodal Ingestion Pipeline

![Multimodal Ingestion Pipeline](docs/images/vortex_pipeline.jpg)

### Modality Engineering & Boundary-Aware Chunking

| Modality | Ingestion Architecture | Semantic Boundary Strategy |
| --- | --- | --- |
| 📄 **PDF Documents** | High-throughput stream parser with layout preservation | Paragraph-aware splitting (~1000 chars) with 200-char sliding context overlap |
| 🎓 **Research Papers** | Grobid TEI/XML parser & benchmark pipeline | Structural extraction segmenting *Abstract*, *Methodology*, *Experiments*, and *Citations* ([Research Benchmark Repo](https://github.com/himaenshuu/LLM-RAG-Pipeline-for-Research-Paper-Q-A)) |
| 🌐 **Live Web URLs** | Headless DOM cleaner & boilerplate extractor | Content hierarchy parsing with SSRF-hardened DNS resolution |
| 🖼️ **Diagrams & Images** | Gemini 2.5 Flash Multimodal Vision OCR | Mathematical and architectural diagram transcription into structured markdown |
| 💻 **Source Code** | Syntax-aware AST boundary chunker | Context-preserving splitting at function, class, and interface boundaries |
| 📊 **Spreadsheets & CSV** | Vectorized Pandas streaming tokenizer | Row-batching with automated markdown table header injection per chunk |

> [!TIP]
> **Research & Algorithmic Foundation**: The specialized scientific paper parsing, Grobid TEI extraction, and embedding benchmark evaluation implemented in Vortex are directly grounded in our standalone research repository: [**LLM-RAG-Pipeline-for-Research-Paper-Q-A**](https://github.com/himaenshuu/LLM-RAG-Pipeline-for-Research-Paper-Q-A).

---

## 🖥️ High-Velocity 3-Panel Review Workspace

![Vortex Review Workspace UI](docs/images/vortex_workspace.jpg)

### Workspace Engineering Highlights

- **Panel 1: Document Vault**: Source catalog supporting instant multi-modality filtering, live indexing status indicators, quota meters, and presigned direct-to-S3 uploads.
- **Panel 2: Copilot Streaming Chat**: Real-time markdown rendering with synchronized inline citation pills that highlight corresponding source chunks on hover.
- **Panel 3: Context Inspector**: Side-by-side evidence inspection displaying raw retrieved text chunks, page numbers, section headers, and Cosine similarity match coefficients.

---

## ⚡ Observability & Real-Time Telemetry

![Vortex AI Telemetry & Dashboard](docs/images/vortex_telemetry.jpg)

### Observability Features

- **Stage-by-Stage Pipeline Timeline**: Real-time visual progress monitoring across 6 distinct lifecycle states (`Upload` ➔ `Parsing` ➔ `Chunking` ➔ `Embedding` ➔ `Indexing` ➔ `Complete`).
- **Telemetry Dashboards**: Live tracking of embedded chunk counts, vector dimensionality (768-D), P95 retrieval latency, and sandboxing status.
- **Redis Pub/Sub Event Streaming**: Decoupled async message broker delivering live job progress and LLM completion tokens over HTTP/2 Server-Sent Events.

---

## 🛠️ Core Engineering Skills & Technology Matrix

### ☁️ Cloud Infrastructure & AWS Architecture Skills

- **Amazon S3 (Scalable Object Storage & Direct Presigned Protocol)**:
  - Implemented zero-server-bottleneck file ingestion using cryptographically signed **S3 Presigned PUT URLs** (`boto3`), offloading massive binary transfers directly from browser to S3.
  - Engineered **Object Key Prefix Partitioning** (`users/{user_id}/docs/{doc_id}/`) with path traversal sanitization and strict MIME-type & byte-quota enforcement.
  - Configured S3 Bucket CORS rules and automated object lifecycle policies.
- **Amazon ECS & AWS Fargate (Serverless Container Orchestration)**:
  - Designed multi-service task definitions for the Next.js 16 frontend, FastAPI API gateway, and isolated Celery worker agents.
  - Configured resource isolation (CPU/RAM limits), horizontal auto-scaling triggers based on queue depth, and health check definitions.
- **Amazon ElastiCache for Redis (Distributed Message Broker & Streams)**:
  - Architected high-throughput Redis caching and task queuing for Celery asynchronous ingestion jobs.
  - Leveraged **Redis Streams (Pub/Sub)** to orchestrate sub-second Server-Sent Events (SSE) token and citation streaming.
- **AWS Identity & Access Management (IAM & Least Privilege)**:
  - Structured least-privilege IAM roles and bucket policies, restricting ingestion workers exclusively to scoped tenant S3 prefixes while blocking bucket enumeration.
- **Amazon VPC & Network Security**:
  - Private subnet isolation for database and worker tiers, VPC Gateway Endpoints for S3 traffic (avoiding public internet traversal), and Security Group whitelisting.
- **Amazon CloudWatch (Container Observability & Alarms)**:
  - Configured structured JSON log streaming, container memory utilization alarms, and worker dead-letter alert routing.

### 🚀 Frontend & UI Systems

- **Next.js 16 (App Router & Turbopack)**: State-of-the-art React 19 architecture, asynchronous request APIs, and optimized server-rendered layouts.
- **Tailwind CSS v4 (`@tailwindcss/postcss` 4.3+)**: Curated *Vortex Pastel* design tokens, custom glassmorphism, responsive CSS grid layouts, and zero-runtime CSS.
- **TypeScript 5.8 (Monorepo Workspaces)**: End-to-end typed DTOs and API contracts shared between frontend (`@vortex/web`) and backend (`@vortex/shared`).
- **Framer Motion & Lucide**: Micro-animations, interactive citation active states, and custom drag-and-drop file ingestion surfaces.

### ⚡ Backend & Distributed Systems

- **FastAPI (Python 3.12+)**: Type-safe REST and SSE streaming endpoints leveraging Python's `asyncio` event loop and `Annotated` dependency injection.
- **SQLAlchemy 2.0 (Async Engine)**: Enterprise relational database access with asynchronous session pooling and strict foreign-key cascading.
- **Celery & Redis**: Distributed task queue handling background document ingestion, retry strategies, and rate-limited API batching.
- **PostgreSQL / Neon Serverless**: ACID-compliant metadata storage for users, documents, processing jobs, and multi-session chat histories.

### 🧠 Vector Search & AI Orchestration

- **Qdrant Cloud Vector Database**: 768-dimensional dense vector indexing with Cosine similarity metric and payload filtering.
- **Google Gemini 2.5 Flash**: Ultra-low latency RAG answer synthesis with system-prompt constraint enforcement for factual citation grounding.
- **Google `text-embedding-004`**: High-performance semantic dense embeddings batched to optimize throughput and API quotas.
- **Sentence-Transformers Cross-Encoder**: Local neural reranking (`ms-marco-MiniLM-L-6-v2`) deployed within Celery workers for maximum precision.

### 🛡️ Enterprise Security & Sandboxing

- **Container Sandboxing**: Docker Compose with `read_only: true`, non-root execution (`USER 1000:1000`), resource limits, and isolated `tmpfs` mounts.
- **SSRF Defense Engine**: DNS resolution validator blocking private subnets (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`), loopback (`127.0.0.0/8`), and cloud instance metadata endpoints (`169.254.169.254`).
- **S3 Object Key Sanitization**: Path traversal and directory escape prevention on all user-supplied upload filenames.
- **Cryptographic JWT Authentication**: HS256-signed bearer token authentication with production secret entropy enforcement.

---

## 📊 Engineering Metrics & Validation

- **Monorepo Build**: `2/2` packages compiled in `10.7s` using Turborepo and Next.js 16 Turbopack (0 errors, 0 warnings).
- **ESLint 9 & TypeScript**: Strict TypeScript linting across all workspace packages with 0 warnings.
- **Unit & Integration Suite**: 7/7 backend test suites passing cleanly (`100%` pass rate).
- **Security Audit**: 0 uncommitted secrets, 0 npm CVEs, 0 Python CVEs, and complete OWASP Top 10 mitigation.

---

<div align="center">

**Built with pride by [Himanshu Raj](https://github.com/himaenshuu)**  
*Engineered for high-throughput, mission-critical multimodal AI workflows.*  
*Research & Algorithmic Foundation: [LLM-RAG-Pipeline-for-Research-Paper-Q-A](https://github.com/himaenshuu/LLM-RAG-Pipeline-for-Research-Paper-Q-A)*

</div>
