import time
from typing import Any
from sqlalchemy.ext.asyncio import AsyncSession
from config import settings
from core.redis import publish_stream_event
from models.chat import ChatMessage

try:
    import google.generativeai as genai
except ImportError:
    genai = None


async def stream_rag_response(
    query: str,
    chunks: list[dict[str, Any]],
    chat_history: list[dict[str, str]],
    session_id: str,
    db: AsyncSession,
) -> None:
    stream_key = f"chat:{session_id}"
    t0 = time.time()

    # Send citation chunk metadata first
    await publish_stream_event(stream_key, "citation", {
        "chunks": chunks,
        "session_id": session_id,
    })

    # Construct context text
    context_blocks = []
    for idx, c in enumerate(chunks, 1):
        source = c.get("source_title", "Document")
        page = f" (Page {c['page_number']})" if c.get("page_number") else ""
        section = f" [{c['section']}]" if c.get("section") else ""
        context_blocks.append(f"[{idx}] {source}{page}{section}:\n{c['content']}")

    context_str = "\n\n".join(context_blocks)

    system_instruction = (
        "You are Vortex, an intelligent, high-precision multimodal RAG copilot. "
        "Your task is to answer the user query based solely on the provided numbered Context blocks. "
        "Strict Guidelines:\n"
        "1. Every factual statement must cite the source chunk using inline brackets, e.g. [1], [2].\n"
        "2. If the context does not contain sufficient information to answer the question with certainty, clearly state what is missing.\n"
        "3. Provide rich, markdown-formatted answers with clear sections, bullet points, and code blocks where appropriate."
    )

    prompt = (
        f"{system_instruction}\n\n"
        f"--- CONTEXT ---\n{context_str}\n\n"
        f"--- USER QUERY ---\n{query}"
    )

    full_answer_text = ""
    token_count = 0

    if not settings.GEMINI_API_KEY or not genai:
        mock_answer = (
            f"**[Demo Mode — No Gemini API Key Configured]**\n\n"
            f"Retrieved {len(chunks)} relevant context chunks for your query: *\"{query}\"*.\n\n"
            f"Top matching source: **{chunks[0].get('source_title', 'Document') if chunks else 'None'}** [1].\n\n"
            f"Configure `GEMINI_API_KEY` in `.env` to enable real-time Gemini 2.5 Flash generation."
        )
        for word in mock_answer.split(" "):
            full_answer_text += word + " "
            token_count += 1
            await publish_stream_event(stream_key, "token", {
                "token": word + " ",
                "session_id": session_id,
            })
    else:
        try:
            model = genai.GenerativeModel(settings.GEMINI_LLM_MODEL)
            response = model.generate_content(prompt, stream=True)

            for chunk in response:
                if chunk.text:
                    full_answer_text += chunk.text
                    token_count += len(chunk.text.split())
                    await publish_stream_event(stream_key, "token", {
                        "token": chunk.text,
                        "session_id": session_id,
                    })
        except Exception as e:
            error_msg = f"\n\n*(Error generating LLM completion: {str(e)})*"
            full_answer_text += error_msg
            await publish_stream_event(stream_key, "token", {
                "token": error_msg,
                "session_id": session_id,
            })

    latency_ms = int((time.time() - t0) * 1000)

    # Persist assistant message in DB
    assistant_msg = ChatMessage(
        session_id=session_id,
        role="assistant",
        content=full_answer_text,
        retrieved_chunks=chunks,
        model_used=settings.GEMINI_LLM_MODEL,
        token_count=token_count,
        latency_ms=latency_ms,
    )
    db.add(assistant_msg)
    await db.commit()

    # Emit done event
    await publish_stream_event(stream_key, "done", {
        "session_id": session_id,
        "metadata": {
            "model": settings.GEMINI_LLM_MODEL,
            "tokens": token_count,
            "latency_ms": latency_ms,
        }
    })
