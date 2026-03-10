"use client";

import React, { useState, useEffect } from "react";
import { DocumentDTO, MODALITY_CONFIG } from "@vortex/shared";
import { api } from "@/lib/api-client";
import { Activity, CheckCircle2, AlertCircle, Loader2 } from "lucide-react";
import { formatBytes } from "@/lib/utils";

export default function PipelinePage() {
  const [documents, setDocuments] = useState<DocumentDTO[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchDocs = async () => {
      try {
        const res = await api.listDocuments();
        setDocuments(res.items);
      } catch (e) {
        console.error("Failed to load documents:", e);
      } finally {
        setLoading(false);
      }
    };
    fetchDocs();
  }, []);

  return (
    <div className="flex-1 flex flex-col h-full overflow-y-auto p-8 bg-[#FAFBFD] custom-scrollbar">
      {/* Header */}
      <div className="mb-8">
        <div className="flex items-center gap-2 text-[#7B68EE] mb-1">
          <Activity className="w-5 h-5" />
          <span className="text-xs font-semibold uppercase tracking-wider">Telemetry & Orchestration</span>
        </div>
        <h1 className="text-xl font-bold text-[#1D1D1F]">Ingestion Pipeline Dashboard</h1>
        <p className="text-xs text-[#6E6E73] mt-1">
          Real-time metrics, asynchronous task execution stages, and vector embedding throughput.
        </p>
      </div>

      {/* Metrics Highlights */}
      <div className="grid grid-cols-4 gap-4 mb-8">
        <div className="bg-white p-4 rounded-2xl border border-[#E8E8ED] shadow-xs">
          <p className="text-xs text-[#6E6E73]">Total Indexed Documents</p>
          <p className="text-2xl font-bold text-[#1D1D1F] mt-1">{documents.length}</p>
        </div>
        <div className="bg-white p-4 rounded-2xl border border-[#E8E8ED] shadow-xs">
          <p className="text-xs text-[#6E6E73]">Total Embedded Chunks</p>
          <p className="text-2xl font-bold text-[#7B68EE] mt-1">
            {documents.reduce((acc, d) => acc + (d.chunk_count || 0), 0)}
          </p>
        </div>
        <div className="bg-white p-4 rounded-2xl border border-[#E8E8ED] shadow-xs">
          <p className="text-xs text-[#6E6E73]">Vector Dimensionality</p>
          <p className="text-2xl font-bold text-[#1D1D1F] mt-1">768-D</p>
        </div>
        <div className="bg-white p-4 rounded-2xl border border-[#E8E8ED] shadow-xs">
          <p className="text-xs text-[#6E6E73]">Isolation Status</p>
          <p className="text-2xl font-bold text-[#34C759] mt-1">Active</p>
        </div>
      </div>

      {/* Pipeline Status Table */}
      <div className="bg-white rounded-2xl border border-[#E8E8ED] shadow-xs overflow-hidden">
        <div className="p-4 border-b border-[#E8E8ED] flex items-center justify-between">
          <h2 className="text-sm font-semibold text-[#1D1D1F]">Document Ingestion History</h2>
        </div>

        {loading ? (
          <div className="p-12 text-center text-xs text-[#6E6E73] flex items-center justify-center gap-2">
            <Loader2 className="w-4 h-4 animate-spin text-[#7B68EE]" />
            <span>Loading pipeline telemetry...</span>
          </div>
        ) : documents.length === 0 ? (
          <div className="p-12 text-center text-xs text-[#6E6E73]">
            No documents in ingestion pipeline. Upload a document from the RAG Workspace.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#FAFBFD] border-b border-[#E8E8ED] text-[#6E6E73] font-medium">
                <tr>
                  <th className="p-3.5 pl-5">Document</th>
                  <th className="p-3.5">Modality</th>
                  <th className="p-3.5">Size</th>
                  <th className="p-3.5">Chunks</th>
                  <th className="p-3.5">Status</th>
                  <th className="p-3.5 pr-5">Date</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E8E8ED]">
                {documents.map((doc) => {
                  const modalityInfo = MODALITY_CONFIG[doc.modality] || {
                    label: doc.modality,
                    color: "#6E6E73",
                  };

                  return (
                    <tr key={doc.id} className="hover:bg-[#FAFBFD] transition-colors">
                      <td className="p-3.5 pl-5 font-medium text-[#1D1D1F]">{doc.title}</td>
                      <td className="p-3.5">
                        <span
                          className="px-2 py-0.5 rounded text-[10px] font-semibold text-white uppercase"
                          style={{ backgroundColor: modalityInfo.color }}
                        >
                          {modalityInfo.label}
                        </span>
                      </td>
                      <td className="p-3.5 text-[#6E6E73]">
                        {doc.file_size_bytes ? formatBytes(doc.file_size_bytes) : "N/A"}
                      </td>
                      <td className="p-3.5 font-mono text-[#1D1D1F]">{doc.chunk_count}</td>
                      <td className="p-3.5">
                        {doc.status === "indexed" && (
                          <span className="inline-flex items-center gap-1 text-[#34C759] font-medium">
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            Indexed
                          </span>
                        )}
                        {doc.status === "processing" && (
                          <span className="inline-flex items-center gap-1 text-[#7B68EE] font-medium">
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                            Processing
                          </span>
                        )}
                        {doc.status === "failed" && (
                          <span className="inline-flex items-center gap-1 text-[#FF3B30] font-medium">
                            <AlertCircle className="w-3.5 h-3.5" />
                            Failed
                          </span>
                        )}
                      </td>
                      <td className="p-3.5 pr-5 text-[#6E6E73]">
                        {new Date(doc.created_at).toLocaleString()}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
