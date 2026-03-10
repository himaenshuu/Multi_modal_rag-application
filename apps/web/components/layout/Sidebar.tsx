"use client";

import React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Sparkles, Activity, FolderOpen, Settings, ShieldCheck } from "lucide-react";

export function Sidebar() {
  const pathname = usePathname();

  const navItems = [
    { label: "RAG Workspace", href: "/workspace", icon: Sparkles },
    { label: "Pipeline Status", href: "/pipeline", icon: Activity },
    { label: "Document Vault", href: "/documents", icon: FolderOpen },
    { label: "System Config", href: "/settings", icon: Settings },
  ];

  return (
    <nav className="w-64 border-r border-[#E8E8ED] bg-[#FAFBFD] flex flex-col h-screen shrink-0">
      {/* Brand Header */}
      <div className="p-5 border-b border-[#E8E8ED] flex items-center gap-2.5 bg-white">
        <div className="w-8 h-8 rounded-xl bg-linear-to-tr from-[#7B68EE] to-[#5AC8FA] flex items-center justify-center text-white font-bold text-sm shadow-xs">
          V
        </div>
        <div>
          <h1 className="text-sm font-semibold text-[#1D1D1F] tracking-tight">Vortex AI</h1>
          <p className="text-[11px] text-[#6E6E73]">Multimodal Agent Engine</p>
        </div>
      </div>

      {/* Navigation Links */}
      <div className="flex-1 p-3 space-y-1">
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = pathname.startsWith(item.href);

          return (
            <Link
              key={item.href}
              href={item.href}
              className={`flex items-center gap-3 px-3 py-2 rounded-xl text-xs font-medium transition-all ${
                isActive
                  ? "bg-[#E8E3FD] text-[#7B68EE] font-semibold"
                  : "text-[#6E6E73] hover:bg-[#F5F5F7] hover:text-[#1D1D1F]"
              }`}
            >
              <Icon className={`w-4 h-4 ${isActive ? "text-[#7B68EE]" : "text-[#AEAEB2]"}`} />
              <span>{item.label}</span>
            </Link>
          );
        })}
      </div>

      {/* Status Footer */}
      <div className="p-4 border-t border-[#E8E8ED] bg-white">
        <div className="flex items-center gap-2 text-xs text-[#34C759] font-medium">
          <ShieldCheck className="w-4 h-4" />
          <span>Tenant Isolated (Qdrant)</span>
        </div>
        <p className="text-[10px] text-[#AEAEB2] mt-1">Docker Sandboxed • Python 3.12</p>
        <p className="text-[10px] text-[#86868B] mt-2 pt-2 border-t border-[#F2F2F7]">
          © 2026 Vortex AI • <span className="font-medium text-[#1D1D1F]">Himanshu Raj</span>
        </p>
      </div>
    </nav>
  );
}
