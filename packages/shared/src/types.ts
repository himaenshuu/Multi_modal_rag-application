import { DocumentModality, DocumentStatus, JobStage } from "./constants";

export interface UserDTO {
  id: string;
  email: string;
  name: string;
  avatar_url?: string | null;
  provider: "google" | "github";
  storage_used_bytes: number;
  storage_quota_bytes: number;
  created_at: string;
}

export interface DocumentDTO {
  id: string;
  user_id: string;
  title: string;
  modality: DocumentModality;
  status: DocumentStatus;
  s3_key?: string | null;
  source_url?: string | null;
  file_size_bytes?: number | null;
  mime_type?: string | null;
  chunk_count: number;
  metadata_json?: Record<string, unknown> | null;
  created_at: string;
}

export interface DocumentListResponse {
  items: DocumentDTO[];
  total: number;
}

export interface ProcessingJobDTO {
  id: string;
  document_id: string;
  user_id: string;
  current_stage: JobStage;
  stages_completed: Record<string, { duration_ms?: number; completed_at?: string; [key: string]: unknown }>;
  error_message?: string | null;
  celery_task_id?: string | null;
  started_at: string;
  completed_at?: string | null;
}

export interface RetrievedChunk {
  point_id: string;
  score: number;
  document_id: string;
  source_title: string;
  modality: DocumentModality;
  chunk_index: number;
  content: string;
  page_number?: number | null;
  section?: string | null;
  file_path?: string | null;
  language?: string | null;
  row_range?: string | null;
}

export interface ChatMessageDTO {
  id: string;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  retrieved_chunks?: RetrievedChunk[] | null;
  model_used?: string | null;
  token_count?: number | null;
  latency_ms?: number | null;
  created_at: string;
}

export interface ChatSessionDTO {
  id: string;
  user_id: string;
  title: string;
  document_ids?: string[] | null;
  created_at: string;
  messages?: ChatMessageDTO[];
}

export type SSEEvent =
  | { type: "token"; content: string; session_id: string }
  | { type: "citation"; chunks: RetrievedChunk[] }
  | { type: "done"; metadata: { model: string; tokens: number; latency_ms: number } }
  | { type: "job_stage"; job_id: string; stage: JobStage; status: "started" | "completed" | "failed"; duration_ms?: number; data?: Record<string, unknown> }
  | { type: "error"; message: string };
