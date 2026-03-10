"use client";

import React, { useState, useRef, useEffect } from "react";
import { ChatMessageDTO } from "@vortex/shared";
import { CitationBadge } from "./CitationBadge";
import { Send, Bot, User, Sparkles, Loader2 } from "lucide-react";

interface ChatPanelProps {
  messages: ChatMessageDTO[];
  isStreaming: boolean;
  streamingContent: string;
  onSendMessage: (query: string) => void;
  onCitationClick: (index: number) => void;
  activeCitationIndex: number | null;
  selectedDocCount: number;
}

export function ChatPanel({
  messages,
  isStreaming,
  streamingContent,
  onSendMessage,
  onCitationClick,
  activeCitationIndex,
  selectedDocCount,
}: ChatPanelProps) {
  const [input, setInput] = useState("");
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamingContent, isStreaming]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isStreaming) return;
    onSendMessage(input.trim());
    setInput("");
  };

  const renderContentWithCitations = (text: string) => {
    const parts = text.split(/(\[\d+\])/g);
    return parts.map((part, idx) => {
      const match = part.match(/\[(\d+)\]/);
      if (match) {
        const citationNum = parseInt(match[1], 10);
        return (
          <CitationBadge
            key={idx}
            index={citationNum}
            onClick={onCitationClick}
            isActive={activeCitationIndex === citationNum - 1}
          />
        );
      }
      return <span key={idx}>{part}</span>;
    });
  };

  return (
    <main className="flex-1 flex flex-col h-full bg-white overflow-hidden">
      {/* Messages Scroll Area */}
      <div className="flex-1 overflow-y-auto p-6 space-y-6 custom-scrollbar">
        {messages.length === 0 && !isStreaming ? (
          <div className="h-full flex flex-col items-center justify-center text-center max-w-md mx-auto">
            <div className="w-12 h-12 rounded-2xl bg-[#E8E3FD] text-[#7B68EE] flex items-center justify-center mb-4 shadow-sm">
              <Sparkles className="w-6 h-6" />
            </div>
            <h2 className="text-lg font-semibold text-[#1D1D1F] mb-2">Vortex Multimodal Copilot</h2>
            <p className="text-xs text-[#6E6E73] leading-relaxed mb-6">
              Ask cross-modal questions over indexed PDFs, research papers, web pages, code, images, and datasets.
            </p>
            <div className="grid grid-cols-2 gap-2 w-full text-left">
              {[
                "Summarize key findings from the uploaded papers",
                "Compare architectural trade-offs in source code",
                "Extract structured data tables from spreadsheet",
                "Explain the diagram uploaded in the image",
              ].map((prompt, i) => (
                <button
                  key={i}
                  type="button"
                  onClick={() => onSendMessage(prompt)}
                  className="p-2.5 rounded-xl border border-[#E8E8ED] bg-[#FAFBFD] hover:border-[#7B68EE] hover:bg-white text-xs text-[#1D1D1F] transition-all cursor-pointer text-left"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <>
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex gap-3 max-w-3xl ${
                  msg.role === "user" ? "ml-auto flex-row-reverse" : "mr-auto"
                }`}
              >
                <div
                  className={`w-7 h-7 rounded-lg flex items-center justify-center shrink-0 text-xs font-semibold ${
                    msg.role === "user"
                      ? "bg-[#1D1D1F] text-white"
                      : "bg-[#7B68EE] text-white"
                  }`}
                >
                  {msg.role === "user" ? <User className="w-4 h-4" /> : <Bot className="w-4 h-4" />}
                </div>

                <div
                  className={`p-4 rounded-2xl text-xs leading-relaxed ${
                    msg.role === "user"
                      ? "bg-[#F5F5F7] text-[#1D1D1F] font-medium"
                      : "bg-white border border-[#E8E8ED] text-[#1D1D1F] shadow-xs"
                  }`}
                >
                  <div className="whitespace-pre-wrap">
                    {renderContentWithCitations(msg.content)}
                  </div>
                  {msg.latency_ms && (
                    <div className="mt-2 text-[10px] text-[#AEAEB2] flex items-center gap-2">
                      <span>Model: {msg.model_used || "gemini-2.5-flash"}</span>
                      <span>• {msg.latency_ms}ms</span>
                    </div>
                  )}
                </div>
              </div>
            ))}

            {isStreaming && (
              <div className="flex gap-3 max-w-3xl mr-auto">
                <div className="w-7 h-7 rounded-lg bg-[#7B68EE] text-white flex items-center justify-center shrink-0">
                  <Bot className="w-4 h-4" />
                </div>
                <div className="p-4 rounded-2xl bg-white border border-[#E8E8ED] text-[#1D1D1F] shadow-xs text-xs leading-relaxed max-w-2xl">
                  <div className="whitespace-pre-wrap">
                    {renderContentWithCitations(streamingContent)}
                  </div>
                  <div className="flex items-center gap-1.5 mt-2 text-[11px] text-[#7B68EE]">
                    <Loader2 className="w-3 h-3 animate-spin" />
                    <span>Streaming response...</span>
                  </div>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </>
        )}
      </div>

      {/* Input Area */}
      <div className="p-4 border-t border-[#E8E8ED] bg-white">
        <form onSubmit={handleSubmit} className="relative max-w-3xl mx-auto">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit(e);
              }
            }}
            placeholder={
              selectedDocCount > 0
                ? `Ask questions over ${selectedDocCount} selected source(s)...`
                : "Ask questions over all indexed sources..."
            }
            rows={2}
            className="w-full bg-[#F5F5F7] text-xs text-[#1D1D1F] p-3 pr-12 rounded-xl outline-none focus:ring-2 focus:ring-[#7B68EE] border border-transparent resize-none"
          />
          <button
            type="submit"
            disabled={!input.trim() || isStreaming}
            className="absolute right-2.5 bottom-3.5 p-1.5 bg-[#7B68EE] text-white rounded-lg hover:bg-[#6C5CE7] disabled:opacity-40 disabled:hover:bg-[#7B68EE] transition-all cursor-pointer"
          >
            <Send className="w-3.5 h-3.5" />
          </button>
        </form>
      </div>
    </main>
  );
}
