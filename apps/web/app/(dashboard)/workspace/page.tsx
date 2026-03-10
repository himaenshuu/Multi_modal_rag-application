"use client";

import React, { useState, useEffect, useCallback } from "react";
import { DocumentDTO, ChatMessageDTO, RetrievedChunk } from "@vortex/shared";
import { api } from "@/lib/api-client";
import { SourcePanel } from "@/components/workspace/SourcePanel";
import { ChatPanel } from "@/components/workspace/ChatPanel";
import { ContextInspector } from "@/components/workspace/ContextInspector";
import { FileDropzoneModal } from "@/components/upload/FileDropzone";

export default function WorkspacePage() {
  const [documents, setDocuments] = useState<DocumentDTO[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [messages, setMessages] = useState<ChatMessageDTO[]>([]);
  const [retrievedChunks, setRetrievedChunks] = useState<RetrievedChunk[]>([]);
  const [activeCitationIndex, setActiveCitationIndex] = useState<number | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingContent, setStreamingContent] = useState("");
  const [isUploadModalOpen, setIsUploadModalOpen] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);

  // Initialize dev token if none exists
  useEffect(() => {
    const initAuth = async () => {
      const existingToken = localStorage.getItem("vortex_token");
      if (!existingToken) {
        try {
          const res = await api.getDevToken("developer@vortex.ai");
          localStorage.setItem("vortex_token", res.access_token);
        } catch (e) {
          console.error("Failed to generate dev token:", e);
        }
      }
      loadDocuments();
    };
    initAuth();
  }, []);

  const loadDocuments = async () => {
    try {
      const res = await api.listDocuments();
      setDocuments(res.items);
    } catch (err) {
      console.error("Failed to load documents:", err);
    }
  };

  const handleToggleDocSelection = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  const handleDeleteDocument = async (docId: string) => {
    try {
      await api.deleteDocument(docId);
      setDocuments((prev) => prev.filter((d) => d.id !== docId));
      setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
    } catch (err) {
      console.error("Failed to delete document:", err);
    }
  };

  const handleSendMessage = async (query: string) => {
    const tempUserMsg: ChatMessageDTO = {
      id: `temp-${Date.now()}`,
      session_id: sessionId || "new-session",
      role: "user",
      content: query,
      created_at: new Date().toISOString(),
    };

    setMessages((prev) => [...prev, tempUserMsg]);
    setIsStreaming(true);
    setStreamingContent("");
    setActiveCitationIndex(null);

    try {
      const askRes = await api.askQuery({
        query,
        session_id: sessionId || undefined,
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : undefined,
        top_k: 8,
      });

      const currentSessionId = askRes.session_id;
      setSessionId(currentSessionId);

      // Connect to SSE Stream from FastAPI
      const streamUrl = `http://localhost:8000/api/query/stream/${currentSessionId}`;
      const eventSource = new EventSource(streamUrl);

      eventSource.addEventListener("citation", (event: any) => {
        try {
          const payload = JSON.parse(event.data);
          if (payload.chunks) {
            setRetrievedChunks(payload.chunks);
          }
        } catch (e) {
          console.error("Error parsing citation event", e);
        }
      });

      eventSource.addEventListener("token", (event: any) => {
        try {
          const payload = JSON.parse(event.data);
          if (payload.token) {
            setStreamingContent((prev) => prev + payload.token);
          }
        } catch (e) {
          console.error("Error parsing token event", e);
        }
      });

      eventSource.addEventListener("done", () => {
        setIsStreaming(false);
        eventSource.close();
        
        // Finalize message
        setMessages((prev) => [
          ...prev,
          {
            id: `msg-${Date.now()}`,
            session_id: currentSessionId,
            role: "assistant",
            content: streamingContent,
            retrieved_chunks: retrievedChunks,
            model_used: "gemini-2.5-flash",
            created_at: new Date().toISOString(),
          },
        ]);
        setStreamingContent("");
      });

      eventSource.onerror = () => {
        setIsStreaming(false);
        eventSource.close();
      };
    } catch (err) {
      console.error("Failed to execute RAG query:", err);
      setIsStreaming(false);
    }
  };

  const handleCitationClick = useCallback((index: number) => {
    setActiveCitationIndex(index - 1);
  }, []);

  return (
    <div className="flex-1 flex h-full overflow-hidden bg-white">
      {/* 1. Left Document Panel */}
      <SourcePanel
        documents={documents}
        selectedDocIds={selectedDocIds}
        onToggleDocSelection={handleToggleDocSelection}
        onOpenUploadModal={() => setIsUploadModalOpen(true)}
        onDeleteDocument={handleDeleteDocument}
      />

      {/* 2. Center Chat & Review Panel */}
      <ChatPanel
        messages={messages}
        isStreaming={isStreaming}
        streamingContent={streamingContent}
        onSendMessage={handleSendMessage}
        onCitationClick={handleCitationClick}
        activeCitationIndex={activeCitationIndex}
        selectedDocCount={selectedDocIds.length}
      />

      {/* 3. Right Context Inspector */}
      <ContextInspector
        chunks={retrievedChunks}
        activeChunkIndex={activeCitationIndex}
        onSelectChunk={(idx) => setActiveCitationIndex(idx)}
      />

      {/* File Upload Modal */}
      <FileDropzoneModal
        isOpen={isUploadModalOpen}
        onClose={() => setIsUploadModalOpen(false)}
        onUploadSuccess={loadDocuments}
      />
    </div>
  );
}
