"use client";

import React from "react";
import { Settings, Shield, HardDrive, Cpu } from "lucide-react";

export default function SettingsPage() {
  return (
    <div className="flex-1 flex flex-col h-full overflow-y-auto p-8 bg-[#FAFBFD] custom-scrollbar">
      <div className="mb-8">
        <div className="flex items-center gap-2 text-[#7B68EE] mb-1">
          <Settings className="w-5 h-5" />
          <span className="text-xs font-semibold uppercase tracking-wider">Configuration</span>
        </div>
        <h1 className="text-xl font-bold text-[#1D1D1F]">System & Vector Settings</h1>
        <p className="text-xs text-[#6E6E73] mt-1">
          Engine parameters, embedding dimensionality, and cloud storage allocations.
        </p>
      </div>

      <div className="max-w-2xl space-y-6">
        {/* Storage Card */}
        <div className="bg-white p-6 rounded-2xl border border-[#E8E8ED] shadow-xs">
          <div className="flex items-center gap-3 mb-4">
            <div className="w-8 h-8 rounded-xl bg-[#E8E3FD] text-[#7B68EE] flex items-center justify-center">
              <HardDrive className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-[#1D1D1F]">AWS S3 Storage Quota</h2>
              <p className="text-xs text-[#6E6E73]">Per-account cloud storage allocation</p>
            </div>
          </div>
          <div className="w-full bg-[#E8E8ED] h-2 rounded-full overflow-hidden mb-2">
            <div className="bg-[#7B68EE] h-full w-[12%]" />
          </div>
          <p className="text-xs text-[#6E6E73]">60 MB used of 500 MB quota (12%)</p>
        </div>

        {/* AI Models Card */}
        <div className="bg-white p-6 rounded-2xl border border-[#E8E8ED] shadow-xs">
          <div className="flex items-center gap-3 mb-4">
            <div className="w-8 h-8 rounded-xl bg-[#E8F8EE] text-[#34C759] flex items-center justify-center">
              <Cpu className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-[#1D1D1F]">Model Configuration</h2>
              <p className="text-xs text-[#6E6E73]">Active LLM and Embedding models</p>
            </div>
          </div>
          <div className="space-y-3 text-xs">
            <div className="flex justify-between py-2 border-b border-[#E8E8ED]">
              <span className="text-[#6E6E73]">Generation LLM</span>
              <span className="font-mono font-medium text-[#1D1D1F]">Google Gemini 2.5 Flash</span>
            </div>
            <div className="flex justify-between py-2 border-b border-[#E8E8ED]">
              <span className="text-[#6E6E73]">Embedding Model</span>
              <span className="font-mono font-medium text-[#1D1D1F]">models/text-embedding-004 (768-D)</span>
            </div>
            <div className="flex justify-between py-2 border-b border-[#E8E8ED]">
              <span className="text-[#6E6E73]">Reranker Model</span>
              <span className="font-mono font-medium text-[#1D1D1F]">ms-marco-MiniLM-L-6-v2 (CrossEncoder)</span>
            </div>
            <div className="flex justify-between py-2">
              <span className="text-[#6E6E73]">Vector Distance Metric</span>
              <span className="font-mono font-medium text-[#1D1D1F]">Cosine Similarity</span>
            </div>
          </div>
        </div>

        {/* Security & Tenant Isolation */}
        <div className="bg-white p-6 rounded-2xl border border-[#E8E8ED] shadow-xs">
          <div className="flex items-center gap-3 mb-4">
            <div className="w-8 h-8 rounded-xl bg-[#FFF4E5] text-[#FF9500] flex items-center justify-center">
              <Shield className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-[#1D1D1F]">Multi-Tenant Isolation</h2>
              <p className="text-xs text-[#6E6E73]">Cryptographic JWT & Qdrant payload filters</p>
            </div>
          </div>
          <p className="text-xs text-[#6E6E73] leading-relaxed">
            Every vector stored in Qdrant is indexed with an immutable <code className="bg-[#F5F5F7] px-1 py-0.5 rounded text-[#1D1D1F]">user_id</code> keyword payload.
            All similarity searches enforce user-scoped filter conditions at query time, preventing cross-tenant information leakage.
          </p>
        </div>
      </div>
    </div>
  );
}
