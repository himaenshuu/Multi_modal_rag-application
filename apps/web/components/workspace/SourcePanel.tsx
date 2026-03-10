"use client";

import React, { useState } from "react";
import { DocumentDTO, DocumentModality, MODALITY_CONFIG } from "@vortex/shared";
import { formatBytes } from "@/lib/utils";
import {
  FileText,
  Globe,
  GraduationCap,
  Image as ImageIcon,
  Code,
  Table,
  Plus,
  Trash2,
  CheckCircle2,
  Loader2,
  AlertCircle,
  Search,
} from "lucide-react";

interface SourcePanelProps {
  documents: DocumentDTO[];
  selectedDocIds: string[];
  onToggleDocSelection: (docId: string) => void;
  onOpenUploadModal: () => void;
  onDeleteDocument: (docId: string) => void;
}

const ICONS = {
  [DocumentModality.PDF]: FileText,
  [DocumentModality.URL]: Globe,
  [DocumentModality.RESEARCH_PAPER]: GraduationCap,
  [DocumentModality.IMAGE]: ImageIcon,
  [DocumentModality.CODE]: Code,
  [DocumentModality.SPREADSHEET]: Table,
};

export function SourcePanel({
  documents,
  selectedDocIds,
  onToggleDocSelection,
  onOpenUploadModal,
  onDeleteDocument,
}: SourcePanelProps) {
  const [search, setSearch] = useState("");
  const [activeFilter, setActiveFilter] = useState<DocumentModality | "all">("all");

  const filteredDocs = documents.filter((doc) => {
    const matchesSearch = doc.title.toLowerCase().includes(search.toLowerCase());
    const matchesFilter = activeFilter === "all" || doc.modality === activeFilter;
    return matchesSearch && matchesFilter;
  });

  return (
    <aside className="w-80 border-r border-[#E8E8ED] bg-[#FAFBFD] flex flex-col h-full overflow-hidden">
      {/* Header & Add Button */}
      <div className="p-4 border-b border-[#E8E8ED] bg-white flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-[#1D1D1F]">Document Vault</h2>
          <p className="text-xs text-[#6E6E73]">{documents.length} sources indexed</p>
        </div>
        <button
          type="button"
          onClick={onOpenUploadModal}
          className="inline-flex items-center gap-1 px-2.5 py-1.5 bg-[#7B68EE] text-white text-xs font-medium rounded-lg hover:bg-[#6C5CE7] transition-all shadow-xs cursor-pointer"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>Add Source</span>
        </button>
      </div>

      {/* Search Input */}
      <div className="p-3 border-b border-[#E8E8ED] bg-white">
        <div className="relative">
          <Search className="w-3.5 h-3.5 absolute left-2.5 top-2.5 text-[#AEAEB2]" />
          <input
            type="text"
            placeholder="Search indexed files..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full bg-[#F5F5F7] text-xs text-[#1D1D1F] pl-8 pr-3 py-1.5 rounded-lg outline-none focus:ring-1 focus:ring-[#7B68EE]"
          />
        </div>
      </div>

      {/* Modality Filter Pills */}
      <div className="flex items-center gap-1.5 p-3 overflow-x-auto border-b border-[#E8E8ED] custom-scrollbar bg-white">
        <button
          type="button"
          onClick={() => setActiveFilter("all")}
          className={`text-xs px-2.5 py-1 rounded-full whitespace-nowrap font-medium transition-all ${
            activeFilter === "all"
              ? "bg-[#1D1D1F] text-white"
              : "bg-[#F5F5F7] text-[#6E6E73] hover:bg-[#EDEDF0]"
          }`}
        >
          All
        </button>
        {Object.entries(MODALITY_CONFIG).map(([modality, config]) => (
          <button
            key={modality}
            type="button"
            onClick={() => setActiveFilter(modality as DocumentModality)}
            className={`text-xs px-2.5 py-1 rounded-full whitespace-nowrap font-medium transition-all ${
              activeFilter === modality
                ? "bg-[#7B68EE] text-white"
                : "bg-[#F5F5F7] text-[#6E6E73] hover:bg-[#EDEDF0]"
            }`}
          >
            {config.label}
          </button>
        ))}
      </div>

      {/* Documents List */}
      <div className="flex-1 overflow-y-auto p-3 space-y-2 custom-scrollbar">
        {filteredDocs.length === 0 ? (
          <div className="text-center py-10 px-4">
            <p className="text-xs text-[#6E6E73]">No sources found.</p>
            <p className="text-[11px] text-[#AEAEB2] mt-1">Upload a document to begin querying.</p>
          </div>
        ) : (
          filteredDocs.map((doc) => {
            const Icon = ICONS[doc.modality] || FileText;
            const isSelected = selectedDocIds.includes(doc.id);
            const modalityInfo = MODALITY_CONFIG[doc.modality] || { color: "#7B68EE" };

            return (
              <div
                key={doc.id}
                className={`p-2.5 rounded-xl border transition-all flex items-start justify-between group ${
                  isSelected
                    ? "bg-white border-[#7B68EE] shadow-xs ring-1 ring-[#E8E3FD]"
                    : "bg-white border-[#E8E8ED] hover:border-[#C5C5CC]"
                }`}
              >
                <div
                  className="flex items-start gap-2.5 cursor-pointer flex-1 min-w-0"
                  onClick={() => onToggleDocSelection(doc.id)}
                >
                  <div
                    className="w-8 h-8 rounded-lg flex items-center justify-center shrink-0 mt-0.5"
                    style={{ backgroundColor: `${modalityInfo.color}15`, color: modalityInfo.color }}
                  >
                    <Icon className="w-4 h-4" />
                  </div>
                  <div className="flex-1 min-w-0">
                    <p className="text-xs font-medium text-[#1D1D1F] truncate">{doc.title}</p>
                    <div className="flex items-center gap-2 mt-1 text-[11px] text-[#6E6E73]">
                      <span>{doc.chunk_count} chunks</span>
                      {doc.file_size_bytes && <span>• {formatBytes(doc.file_size_bytes)}</span>}
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-1 shrink-0 ml-2">
                  {doc.status === "indexed" && (
                    <span title="Indexed">
                      <CheckCircle2 className="w-3.5 h-3.5 text-[#34C759]" />
                    </span>
                  )}
                  {doc.status === "processing" && (
                    <span title="Processing...">
                      <Loader2 className="w-3.5 h-3.5 text-[#7B68EE] animate-spin" />
                    </span>
                  )}
                  {doc.status === "failed" && (
                    <span title="Failed">
                      <AlertCircle className="w-3.5 h-3.5 text-[#FF3B30]" />
                    </span>
                  )}
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteDocument(doc.id);
                    }}
                    className="opacity-0 group-hover:opacity-100 p-1 text-[#AEAEB2] hover:text-[#FF3B30] transition-opacity cursor-pointer"
                    title="Delete source"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
