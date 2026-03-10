"use client";

import React, { useState, useEffect } from "react";
import { DocumentDTO, MODALITY_CONFIG, DocumentModality } from "@vortex/shared";
import { api } from "@/lib/api-client";
import { formatBytes } from "@/lib/utils";
import { FolderOpen, Trash2, Search, FileText } from "lucide-react";

export default function DocumentsPage() {
  const [documents, setDocuments] = useState<DocumentDTO[]>([]);
  const [search, setSearch] = useState("");
  const [selectedModality, setSelectedModality] = useState<DocumentModality | "all">("all");

  useEffect(() => {
    loadDocuments();
  }, []);

  const loadDocuments = async () => {
    try {
      const res = await api.listDocuments();
      setDocuments(res.items);
    } catch (e) {
      console.error(e);
    }
  };

  const handleDelete = async (docId: string) => {
    try {
      await api.deleteDocument(docId);
      setDocuments((prev) => prev.filter((d) => d.id !== docId));
    } catch (e) {
      console.error(e);
    }
  };

  const filtered = documents.filter((doc) => {
    const matchesSearch = doc.title.toLowerCase().includes(search.toLowerCase());
    const matchesFilter = selectedModality === "all" || doc.modality === selectedModality;
    return matchesSearch && matchesFilter;
  });

  return (
    <div className="flex-1 flex flex-col h-full overflow-y-auto p-8 bg-[#FAFBFD] custom-scrollbar">
      <div className="flex items-center justify-between mb-8">
        <div>
          <div className="flex items-center gap-2 text-[#7B68EE] mb-1">
            <FolderOpen className="w-5 h-5" />
            <span className="text-xs font-semibold uppercase tracking-wider">Repository</span>
          </div>
          <h1 className="text-xl font-bold text-[#1D1D1F]">Document Vault</h1>
          <p className="text-xs text-[#6E6E73] mt-1">
            Manage your persistent vector-indexed documents, chunk schemas, and storage quotas.
          </p>
        </div>
      </div>

      {/* Filters & Search */}
      <div className="flex items-center gap-4 mb-6">
        <div className="relative flex-1 max-w-md">
          <Search className="w-4 h-4 absolute left-3 top-2.5 text-[#AEAEB2]" />
          <input
            type="text"
            placeholder="Search documents..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full bg-white border border-[#E8E8ED] text-xs pl-9 pr-4 py-2 rounded-xl outline-none focus:ring-2 focus:ring-[#7B68EE]"
          />
        </div>

        <select
          value={selectedModality}
          onChange={(e) => setSelectedModality(e.target.value as any)}
          className="bg-white border border-[#E8E8ED] text-xs px-3 py-2 rounded-xl outline-none text-[#1D1D1F]"
        >
          <option value="all">All Modalities</option>
          {Object.entries(MODALITY_CONFIG).map(([mod, conf]) => (
            <option key={mod} value={mod}>
              {conf.label}
            </option>
          ))}
        </select>
      </div>

      {/* Document Grid */}
      <div className="grid grid-cols-3 gap-4">
        {filtered.map((doc) => {
          const modalityInfo = MODALITY_CONFIG[doc.modality] || { label: doc.modality, color: "#7B68EE" };

          return (
            <div
              key={doc.id}
              className="bg-white p-5 rounded-2xl border border-[#E8E8ED] shadow-xs flex flex-col justify-between hover:border-[#C5C5CC] transition-all"
            >
              <div>
                <div className="flex items-center justify-between mb-3">
                  <span
                    className="px-2 py-0.5 rounded text-[10px] font-semibold text-white uppercase"
                    style={{ backgroundColor: modalityInfo.color }}
                  >
                    {modalityInfo.label}
                  </span>
                  <button
                    type="button"
                    onClick={() => handleDelete(doc.id)}
                    className="p-1 text-[#AEAEB2] hover:text-[#FF3B30] transition-colors cursor-pointer"
                    title="Delete document"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>

                <div className="flex items-start gap-2.5 mb-3">
                  <FileText className="w-5 h-5 text-[#7B68EE] shrink-0 mt-0.5" />
                  <h3 className="text-xs font-semibold text-[#1D1D1F] line-clamp-2">{doc.title}</h3>
                </div>
              </div>

              <div className="border-t border-[#E8E8ED] pt-3 flex items-center justify-between text-[11px] text-[#6E6E73]">
                <span>{doc.chunk_count} chunks</span>
                <span>{doc.file_size_bytes ? formatBytes(doc.file_size_bytes) : "Web Page"}</span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
