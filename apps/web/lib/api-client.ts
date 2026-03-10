import { DocumentDTO, DocumentModality, DocumentListResponse, ChatSessionDTO } from "@vortex/shared";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api";

export async function fetchWithAuth<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const token = typeof window !== "undefined" ? localStorage.getItem("vortex_token") : null;
  const headers = new Headers(options.headers || {});
  
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  headers.set("Content-Type", "application/json");

  const response = await fetch(`${API_BASE}${endpoint}`, {
    ...options,
    headers,
  });

  if (!response.ok) {
    const errorBody = await response.text();
    throw new Error(`API Error ${response.status}: ${errorBody}`);
  }

  if (response.status === 204) {
    return {} as T;
  }

  return response.json();
}

export const api = {
  // Auth
  getDevToken: async (email?: string) => {
    const query = email ? `?email=${encodeURIComponent(email)}` : "";
    return fetchWithAuth<{ access_token: string; token_type: string }>(`/auth/dev-token${query}`);
  },

  // Documents
  requestUploadUrl: async (payload: {
    title: string;
    modality: DocumentModality;
    file_size_bytes: number;
    mime_type: string;
  }) => {
    return fetchWithAuth<{
      document_id: string;
      upload_url: string;
      s3_key: string;
      expires_in_seconds: number;
    }>("/documents/upload-url", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  completeUpload: async (documentId: string) => {
    return fetchWithAuth<DocumentDTO>(`/documents/${documentId}/complete-upload`, {
      method: "POST",
    });
  },

  ingestUrl: async (payload: { title: string; url: string }) => {
    return fetchWithAuth<DocumentDTO>("/documents/ingest-url", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  listDocuments: async (modality?: DocumentModality) => {
    const query = modality ? `?modality=${modality}` : "";
    return fetchWithAuth<DocumentListResponse>(`/documents${query}`);
  },

  deleteDocument: async (documentId: string) => {
    return fetchWithAuth<void>(`/documents/${documentId}`, {
      method: "DELETE",
    });
  },

  // Query
  askQuery: async (payload: {
    query: string;
    session_id?: string;
    document_ids?: string[];
    top_k?: number;
  }) => {
    return fetchWithAuth<{
      status: string;
      session_id: string;
      stream_url: string;
    }>("/query/ask", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  listSessions: async () => {
    return fetchWithAuth<ChatSessionDTO[]>("/query/sessions");
  },

  getSession: async (sessionId: string) => {
    return fetchWithAuth<ChatSessionDTO>(`/query/sessions/${sessionId}`);
  },
};
