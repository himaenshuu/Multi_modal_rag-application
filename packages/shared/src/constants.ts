export enum DocumentModality {
  PDF = "pdf",
  URL = "url",
  RESEARCH_PAPER = "research_paper",
  IMAGE = "image",
  CODE = "code",
  SPREADSHEET = "spreadsheet",
}

export enum DocumentStatus {
  UPLOADING = "uploading",
  PROCESSING = "processing",
  INDEXED = "indexed",
  FAILED = "failed",
}

export enum JobStage {
  UPLOAD = "upload",
  PARSING = "parsing",
  CHUNKING = "chunking",
  EMBEDDING = "embedding",
  INDEXING = "indexing",
  COMPLETE = "complete",
}

export const MODALITY_CONFIG = {
  [DocumentModality.PDF]: {
    label: "PDF Document",
    color: "#EF4444",
    icon: "FileText",
    acceptedMimeTypes: ["application/pdf"],
    maxSizeBytes: 50 * 1024 * 1024,
  },
  [DocumentModality.URL]: {
    label: "Web URL",
    color: "#3B82F6",
    icon: "Globe",
    acceptedMimeTypes: [],
    maxSizeBytes: 0,
  },
  [DocumentModality.RESEARCH_PAPER]: {
    label: "Research Paper",
    color: "#8B5CF6",
    icon: "GraduationCap",
    acceptedMimeTypes: ["application/pdf"],
    maxSizeBytes: 50 * 1024 * 1024,
  },
  [DocumentModality.IMAGE]: {
    label: "Image / Diagram",
    color: "#10B981",
    icon: "Image",
    acceptedMimeTypes: ["image/png", "image/jpeg", "image/webp"],
    maxSizeBytes: 20 * 1024 * 1024,
  },
  [DocumentModality.CODE]: {
    label: "Source Code",
    color: "#F59E0B",
    icon: "Code",
    acceptedMimeTypes: ["text/plain", "application/javascript", "text/x-python", "text/typescript"],
    maxSizeBytes: 10 * 1024 * 1024,
  },
  [DocumentModality.SPREADSHEET]: {
    label: "Spreadsheet / CSV",
    color: "#14B8A6",
    icon: "Table",
    acceptedMimeTypes: ["text/csv", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"],
    maxSizeBytes: 30 * 1024 * 1024,
  },
} as const;
