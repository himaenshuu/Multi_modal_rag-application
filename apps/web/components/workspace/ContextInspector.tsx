"use client";

import React from "react";
import { RetrievedChunk } from "@vortex/shared";
import { MODALITY_CONFIG } from "@vortex/shared";
import { Sparkles, Layers, FileText, Hash } from "lucide-react";

interface ContextInspectorProps {
  chunks: RetrievedChunk[];
  activeChunkIndex: number | null;
  onSelectChunk: (idx: number) => void;
}

export function ContextInspector({
  chunks,
  activeChunkIndex,
  onSelectChunk,
}: ContextInspectorProps) {
  if (!chunks || chunks.length === 0) {
    return (
      <aside className="w-80 border-l border-[#E8E8ED] bg-[#FAFBFD] flex flex-col p-6 items-center justify-center text-center text-[#6E6E73]">
        <div className="w-12 h-12 rounded-full bg-[#E8E3FD] flex items-center justify-center text-[#7B68EE] mb-4">
          <Layers className="w-6 h-6" />
        </div>
        <h3 className="text-sm font-semibold text-[#1D1D1F] mb-1">Context Inspector</h3>
        <p className="text-xs leading-relaxed max-w-[200px]">
          Execute a query to inspect the exact retrieved context chunks and similarity scores.
        </p>
      </aside>
    );
  }

  return (
    <aside className="w-96 border-l border-[#E8E8ED] bg-[#FAFBFD] flex flex-col h-full overflow-hidden">
      <div className="p-4 border-b border-[#E8E8ED] flex items-center justify-between bg-white">
        <div className="flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-[#7B68EE]" />
          <h3 className="text-sm font-semibold text-[#1D1D1F]">Retrieved Context</h3>
        </div>
        <span className="text-xs bg-[#E8E3FD] text-[#7B68EE] font-medium px-2 py-0.5 rounded-full">
          {chunks.length} chunks
        </span>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-3 custom-scrollbar">
        {chunks.map((chunk, idx) => {
          const citationNum = idx + 1;
          const isSelected = activeChunkIndex === idx;
          const modalityInfo = MODALITY_CONFIG[chunk.modality] || {
            label: chunk.modality,
            color: "#6E6E73",
          };

          return (
            <div
              key={chunk.point_id || idx}
              onClick={() => onSelectChunk(idx)}
              className={`p-3.5 rounded-xl border transition-all cursor-pointer ${
                isSelected
                  ? "bg-white border-[#7B68EE] ring-2 ring-[#E8E3FD] shadow-sm"
                  : "bg-white border-[#E8E8ED] hover:border-[#C5C5CC] hover:shadow-xs"
              }`}
            >
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-1.5">
                  <span className="w-5 h-5 rounded bg-[#E8E3FD] text-[#7B68EE] text-xs font-bold flex items-center justify-center">
                    {citationNum}
                  </span>
                  <span
                    className="text-[10px] font-semibold uppercase px-1.5 py-0.5 rounded tracking-wide text-white"
                    style={{ backgroundColor: modalityInfo.color }}
                  >
                    {modalityInfo.label}
                  </span>
                </div>
                <div className="flex items-center gap-1 text-xs font-medium text-[#6E6E73]">
                  <Hash className="w-3 h-3" />
                  <span>{(chunk.score * 100).toFixed(1)}%</span>
                </div>
              </div>

              <div className="flex items-center gap-1 text-xs font-medium text-[#1D1D1F] mb-1.5 truncate">
                <FileText className="w-3.5 h-3.5 text-[#6E6E73] shrink-0" />
                <span className="truncate">{chunk.source_title}</span>
                {chunk.page_number && (
                  <span className="text-[11px] text-[#6E6E73] bg-[#F5F5F7] px-1.5 py-0.5 rounded">
                    p. {chunk.page_number}
                  </span>
                )}
                {chunk.section && (
                  <span className="text-[11px] text-[#6E6E73] bg-[#F5F5F7] px-1.5 py-0.5 rounded">
                    {chunk.section}
                  </span>
                )}
              </div>

              <p className="text-xs text-[#6E6E73] leading-relaxed line-clamp-4 bg-[#FAFBFD] p-2 rounded-lg border border-[#E8E8ED] font-mono text-[11px]">
                {chunk.content}
              </p>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
