"use client";

import React from "react";
import { JobStage, ProcessingJobDTO } from "@vortex/shared";
import { CheckCircle2, Circle, Clock, Loader2, AlertCircle } from "lucide-react";

interface PipelineTimelineProps {
  job: ProcessingJobDTO;
}

const STAGES = [
  { key: JobStage.UPLOAD, label: "Upload & S3 Signing" },
  { key: JobStage.PARSING, label: "Modality Parsing (Grobid/OCR/PyPDF)" },
  { key: JobStage.CHUNKING, label: "Semantic Boundary Chunking" },
  { key: JobStage.EMBEDDING, label: "Gemini Embedding (768d)" },
  { key: JobStage.INDEXING, label: "Qdrant Vector Upsert" },
  { key: JobStage.COMPLETE, label: "Ready for Retrieval" },
];

export function PipelineTimeline({ job }: PipelineTimelineProps) {
  return (
    <div className="bg-white rounded-2xl border border-[#E8E8ED] p-6 shadow-xs">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h3 className="text-sm font-semibold text-[#1D1D1F]">Ingestion Pipeline Execution</h3>
          <p className="text-xs text-[#6E6E73]">Job ID: {job.id}</p>
        </div>
        <div className="flex items-center gap-2">
          {job.current_stage === JobStage.COMPLETE ? (
            <span className="inline-flex items-center gap-1 text-xs font-medium bg-[#E8F8EE] text-[#34C759] px-2.5 py-1 rounded-full">
              <CheckCircle2 className="w-3.5 h-3.5" />
              Indexed Successfully
            </span>
          ) : job.error_message ? (
            <span className="inline-flex items-center gap-1 text-xs font-medium bg-[#FFEBEA] text-[#FF3B30] px-2.5 py-1 rounded-full">
              <AlertCircle className="w-3.5 h-3.5" />
              Failed
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 text-xs font-medium bg-[#E8E3FD] text-[#7B68EE] px-2.5 py-1 rounded-full">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Processing: {job.current_stage}
            </span>
          )}
        </div>
      </div>

      <div className="space-y-4">
        {STAGES.map((stage) => {
          const isCompleted =
            job.stages_completed && job.stages_completed[stage.key] !== undefined;
          const isCurrent = job.current_stage === stage.key && !isCompleted;
          const stageData = job.stages_completed ? job.stages_completed[stage.key] : null;

          return (
            <div key={stage.key} className="flex items-start gap-4">
              {/* Status Icon */}
              <div className="pt-0.5">
                {isCompleted ? (
                  <CheckCircle2 className="w-4 h-4 text-[#34C759]" />
                ) : isCurrent ? (
                  <Loader2 className="w-4 h-4 text-[#7B68EE] animate-spin" />
                ) : (
                  <Circle className="w-4 h-4 text-[#E8E8ED]" />
                )}
              </div>

              {/* Stage Info */}
              <div className="flex-1 pb-4 border-b border-[#E8E8ED]/60 flex items-center justify-between">
                <div>
                  <p
                    className={`text-xs font-medium ${
                      isCompleted || isCurrent ? "text-[#1D1D1F]" : "text-[#AEAEB2]"
                    }`}
                  >
                    {stage.label}
                  </p>
                  {typeof stageData?.chunk_count === "number" && (
                    <p className="text-[11px] text-[#6E6E73] mt-0.5">
                      Generated {stageData.chunk_count} chunks
                    </p>
                  )}
                  {typeof stageData?.vector_count === "number" && (
                    <p className="text-[11px] text-[#6E6E73] mt-0.5">
                      Embedded {stageData.vector_count} vectors with Gemini 768d
                    </p>
                  )}
                </div>

                {typeof stageData?.duration_ms === "number" && (
                  <div className="flex items-center gap-1 text-xs text-[#6E6E73] font-mono">
                    <Clock className="w-3 h-3" />
                    <span>{stageData.duration_ms}ms</span>
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
