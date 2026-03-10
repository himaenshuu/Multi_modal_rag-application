import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Vortex — Multimodal Agentic RAG Platform",
  description: "Enterprise-grade multimodal RAG platform with persistent vector search, cross-modal chunking, and real-time citation streaming.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="bg-[#FAFBFD] text-[#1D1D1F] antialiased overflow-hidden min-h-screen">
        {children}
      </body>
    </html>
  );
}
