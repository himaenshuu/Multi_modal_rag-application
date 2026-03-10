"use client";

import React, { useState } from "react";
import { useDropzone } from "react-dropzone";
import { DocumentModality, MODALITY_CONFIG } from "@vortex/shared";
import { api } from "@/lib/api-client";
import { Upload, Globe, X, AlertCircle, Loader2 } from "lucide-react";

interface FileDropzoneModalProps {
  isOpen: boolean;
  onClose: () => void;
  onUploadSuccess: () => void;
}

export function FileDropzoneModal({
  isOpen,
  onClose,
  onUploadSuccess,
}: FileDropzoneModalProps) {
  const [activeTab, setActiveTab] = useState<"file" | "url">("file");
  const [selectedModality, setSelectedModality] = useState<DocumentModality>(DocumentModality.PDF);
  const [urlInput, setUrlInput] = useState("");
  const [urlTitle, setUrlTitle] = useState("");
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [uploadProgress, setUploadProgress] = useState<number>(0);

  const onDrop = async (acceptedFiles: File[]) => {
    if (acceptedFiles.length === 0) return;
    const file = acceptedFiles[0];
    setIsUploading(true);
    setError(null);
    setUploadProgress(10);

    try {
      // 1. Request presigned upload URL from FastAPI
      const presigned = await api.requestUploadUrl({
        title: file.name,
        modality: selectedModality,
        file_size_bytes: file.size,
        mime_type: file.type || "application/octet-stream",
      });

      setUploadProgress(40);

      // 2. Direct streaming PUT to AWS S3 (or dev fallback endpoint)
      if (presigned.upload_url.startsWith("/api")) {
        // Local dev mode fallback
        const formData = new FormData();
        formData.append("file", file);
        await fetch(presigned.upload_url, {
          method: "POST",
          body: formData,
        });
      } else {
        // Production AWS S3 PUT
        await fetch(presigned.upload_url, {
          method: "PUT",
          headers: {
            "Content-Type": file.type || "application/octet-stream",
          },
          body: file,
        });
      }

      setUploadProgress(80);

      // 3. Notify backend to trigger ingestion pipeline
      await api.completeUpload(presigned.document_id);
      setUploadProgress(100);

      onUploadSuccess();
      onClose();
    } catch (err: any) {
      setError(err.message || "Failed to upload file");
    } finally {
      setIsUploading(false);
    }
  };

  const handleUrlSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!urlInput.trim()) return;
    setIsUploading(true);
    setError(null);

    try {
      await api.ingestUrl({
        title: urlTitle.trim() || urlInput.trim(),
        url: urlInput.trim(),
      });
      onUploadSuccess();
      onClose();
    } catch (err: any) {
      setError(err.message || "Failed to ingest web URL");
    } finally {
      setIsUploading(false);
    }
  };

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    maxFiles: 1,
    disabled: isUploading,
  });

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 bg-black/40 backdrop-blur-xs flex items-center justify-center p-4">
      <div className="bg-white w-full max-w-lg rounded-2xl shadow-xl border border-[#E8E8ED] overflow-hidden">
        {/* Modal Header */}
        <div className="p-4 border-b border-[#E8E8ED] flex items-center justify-between">
          <h3 className="text-sm font-semibold text-[#1D1D1F]">Add Document Source</h3>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded-lg text-[#6E6E73] hover:bg-[#F5F5F7] transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Tab Selection */}
        <div className="flex border-b border-[#E8E8ED] bg-[#FAFBFD] p-1.5 gap-1">
          <button
            type="button"
            onClick={() => setActiveTab("file")}
            className={`flex-1 py-1.5 text-xs font-medium rounded-lg transition-all cursor-pointer ${
              activeTab === "file"
                ? "bg-white text-[#1D1D1F] shadow-xs"
                : "text-[#6E6E73] hover:text-[#1D1D1F]"
            }`}
          >
            File Upload (PDF, Papers, Code, CSV, Images)
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("url")}
            className={`flex-1 py-1.5 text-xs font-medium rounded-lg transition-all cursor-pointer ${
              activeTab === "url"
                ? "bg-white text-[#1D1D1F] shadow-xs"
                : "text-[#6E6E73] hover:text-[#1D1D1F]"
            }`}
          >
            Web URL Scraper
          </button>
        </div>

        <div className="p-6">
          {error && (
            <div className="mb-4 p-3 rounded-xl bg-[#FFEBEA] border border-[#FF3B30]/20 flex items-center gap-2 text-xs text-[#FF3B30]">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {activeTab === "file" ? (
            <div>
              {/* Modality Selector */}
              <div className="mb-4">
                <label className="block text-xs font-medium text-[#6E6E73] mb-1.5">
                  Select Document Modality
                </label>
                <div className="grid grid-cols-3 gap-2">
                  {[
                    DocumentModality.PDF,
                    DocumentModality.RESEARCH_PAPER,
                    DocumentModality.IMAGE,
                    DocumentModality.CODE,
                    DocumentModality.SPREADSHEET,
                  ].map((mod) => (
                    <button
                      key={mod}
                      type="button"
                      onClick={() => setSelectedModality(mod)}
                      className={`p-2 text-xs font-medium rounded-lg border text-left transition-all cursor-pointer ${
                        selectedModality === mod
                          ? "bg-[#E8E3FD] border-[#7B68EE] text-[#7B68EE]"
                          : "border-[#E8E8ED] bg-[#FAFBFD] text-[#1D1D1F] hover:bg-[#F5F5F7]"
                      }`}
                    >
                      {MODALITY_CONFIG[mod].label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Dropzone Area */}
              <div
                {...getRootProps()}
                className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all ${
                  isDragActive
                    ? "border-[#7B68EE] bg-[#E8E3FD]/30"
                    : "border-[#E8E8ED] bg-[#FAFBFD] hover:border-[#7B68EE] hover:bg-[#F5F5F7]"
                }`}
              >
                <input {...getInputProps()} />
                <div className="w-10 h-10 rounded-full bg-white border border-[#E8E8ED] flex items-center justify-center mx-auto mb-3 text-[#7B68EE] shadow-xs">
                  <Upload className="w-5 h-5" />
                </div>
                <p className="text-xs font-medium text-[#1D1D1F]">
                  Click to upload or drag & drop
                </p>
                <p className="text-[11px] text-[#6E6E73] mt-1">
                  Supported: PDF, Python/TS code, CSV, PNG, JPG (up to 50MB)
                </p>
              </div>

              {isUploading && (
                <div className="mt-4 space-y-1.5">
                  <div className="flex justify-between text-xs text-[#6E6E73]">
                    <span>Uploading & streaming to S3...</span>
                    <span>{uploadProgress}%</span>
                  </div>
                  <div className="w-full bg-[#E8E8ED] h-1.5 rounded-full overflow-hidden">
                    <div
                      className="bg-[#7B68EE] h-full transition-all duration-300"
                      style={{ width: `${uploadProgress}%` }}
                    />
                  </div>
                </div>
              )}
            </div>
          ) : (
            <form onSubmit={handleUrlSubmit} className="space-y-4">
              <div>
                <label className="block text-xs font-medium text-[#6E6E73] mb-1">
                  Title (Optional)
                </label>
                <input
                  type="text"
                  placeholder="e.g. Next.js Documentation"
                  value={urlTitle}
                  onChange={(e) => setUrlTitle(e.target.value)}
                  className="w-full bg-[#F5F5F7] text-xs text-[#1D1D1F] p-2.5 rounded-lg border border-[#E8E8ED] outline-none focus:ring-1 focus:ring-[#7B68EE]"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-[#6E6E73] mb-1">
                  Web Page URL
                </label>
                <div className="relative">
                  <Globe className="w-3.5 h-3.5 absolute left-2.5 top-3 text-[#AEAEB2]" />
                  <input
                    type="url"
                    required
                    placeholder="https://example.com/article"
                    value={urlInput}
                    onChange={(e) => setUrlInput(e.target.value)}
                    className="w-full bg-[#F5F5F7] text-xs text-[#1D1D1F] pl-8 pr-3 py-2.5 rounded-lg border border-[#E8E8ED] outline-none focus:ring-1 focus:ring-[#7B68EE]"
                  />
                </div>
              </div>

              <button
                type="submit"
                disabled={isUploading || !urlInput.trim()}
                className="w-full py-2 bg-[#7B68EE] text-white text-xs font-medium rounded-lg hover:bg-[#6C5CE7] transition-all disabled:opacity-50 flex items-center justify-center gap-1.5 cursor-pointer"
              >
                {isUploading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                <span>Ingest & Index Web Page</span>
              </button>
            </form>
          )}
        </div>
      </div>
    </div>
  );
}
