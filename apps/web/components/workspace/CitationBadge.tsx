"use client";

import React from "react";

interface CitationBadgeProps {
  index: number;
  onClick?: (index: number) => void;
  isActive?: boolean;
}

export function CitationBadge({ index, onClick, isActive }: CitationBadgeProps) {
  return (
    <button
      type="button"
      onClick={() => onClick && onClick(index)}
      className={`inline-flex items-center justify-center px-1.5 py-0.5 mx-0.5 text-xs font-semibold rounded transition-all cursor-pointer ${
        isActive
          ? "bg-[#7B68EE] text-white shadow-sm ring-2 ring-[#E8E3FD]"
          : "bg-[#E8E3FD] text-[#7B68EE] hover:bg-[#7B68EE] hover:text-white"
      }`}
      title={`View source context [${index}]`}
    >
      [{index}]
    </button>
  );
}
