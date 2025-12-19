"use client";

import React, { useEffect, useRef, useState } from "react";
import { useChat } from "../context/ChatContext";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import rehypeRaw from "rehype-raw";
import { Volume2, UploadCloud } from "lucide-react";
import "highlight.js/styles/atom-one-dark.css";
import OverviewCard from "./OverviewCard";

/* --- Inline styles scoped via .message-prose to remove top margin on first child --- */
const InlineProseAdjust = () => (
  <style>{`
    /* scope: .message-prose ensures we don't affect other prose areas */
    .message-prose > *:first-child { margin-top: 0 !important; }
    .message-prose pre { overflow-x: auto; white-space: pre; word-break: normal; }
    .message-prose code { word-break: break-word; white-space: pre-wrap; }
  `}</style>
);

/* --- Three-dot typing bubble for "typing" system messages --- */
function TypingBubble() {
  return (
    <div className="flex items-center gap-2 rounded-xl px-3 py-2 bg-sage-100/60 w-max">
      <style>{`
        @keyframes pp-bounce { 0%, 80%, 100% { transform: scale(0); } 40% { transform: scale(1); } }
        .pp-dot { width: 8px; height: 8px; border-radius: 9999px; background: rgba(107,112,128,0.9); display:inline-block; }
        .pp-dot:nth-child(1){ animation: pp-bounce 1.4s infinite; }
        .pp-dot:nth-child(2){ animation: pp-bounce 1.4s infinite .2s; }
        .pp-dot:nth-child(3){ animation: pp-bounce 1.4s infinite .4s; }
      `}</style>
      <span className="pp-dot" />
      <span className="pp-dot" />
      <span className="pp-dot" />
    </div>
  );
}

/* --- Summary viewer with hoverable inline citations --- */
function SummaryViewer({ data }) {
  const { final_markdown = "", citations_index = {} } = data || {};
  const containerRef = useRef(null);
  const [tip, setTip] = useState({ show: false, x: 0, y: 0, items: [] });

  // Wrap [1] or [1,2,3] into <sup class="pp-cite" data-cites="1,2,3">[1,2,3]</sup>
  const mdWithCites = (final_markdown || "").replace(
    /\[(\d+(?:\s*,\s*\d+)*)\]/g,
    (m, group) => {
      const nums = group.replace(/\s+/g, "");
      return `<span class="pp-cite" data-cites="${nums}">${m}</span>`;

    }
  );

  useEffect(() => {
    const root = containerRef.current;
    if (!root) return;

    const onOver = (e) => {
      const el = e.target.closest(".pp-cite");
      if (!el) return;
      const nums = (el.getAttribute("data-cites") || "").split(",").filter(Boolean);

      const items = nums
        .map((n) => ({ n, meta: citations_index[String(n)] }))
        .filter((x) => x.meta);

      if (!items.length) return;

      const rect = el.getBoundingClientRect();
      setTip({
        show: true,
        x: rect.left + rect.width / 2,
        y: rect.top - 6,
        items,
      });
    };

    const onOut = (e) => {
      if (e.relatedTarget && e.relatedTarget.closest?.("#pp-cite-tooltip")) {
        return;
      }
      setTip((t) => ({ ...t, show: false }));
    };

    root.addEventListener("mouseover", onOver);
    root.addEventListener("mouseout", onOut);
    return () => {
      root.removeEventListener("mouseover", onOver);
      root.removeEventListener("mouseout", onOut);
    };
  }, [citations_index]);

  useEffect(() => {
    const hide = () => setTip((t) => ({ ...t, show: false }));
    window.addEventListener("scroll", hide, true);
    return () => window.removeEventListener("scroll", hide, true);
  }, []);

  // reuse same component mapping as SummaryCard for consistent styling
  const mdComponents = {
    h1: ({ node, ...props }) => (
      <h1 className="text-2xl md:text-3xl font-extrabold mt-6 mb-3 text-sage-900" {...props} />
    ),
    h2: ({ node, ...props }) => (
      <h2 className="text-xl md:text-2xl font-bold mt-5 mb-3 text-sage-900" {...props} />
    ),
    h3: ({ node, ...props }) => (
      <h3 className="text-lg font-semibold mt-4 mb-2 text-sage-800" {...props} />
    ),
    p: ({ node, ...props }) => (
      <p className="leading-relaxed mb-3 text-sage-700 text-sm md:text-base" {...props} />
    ),
    ul: ({ node, ...props }) => <ul className="list-disc list-inside pl-4 mb-3 space-y-1" {...props} />,
    ol: ({ node, ...props }) => <ol className="list-decimal list-inside pl-4 mb-3 space-y-1" {...props} />,
    li: ({ node, ...props }) => <li className="mb-0 text-sage-700" {...props} />,
    strong: ({ node, ...props }) => <strong className="font-semibold text-sage-900" {...props} />,
    em: ({ node, ...props }) => <em className="italic" {...props} />,
    blockquote: ({ node, ...props }) => (
      <blockquote className="border-l-2 border-sage-100 pl-4 italic text-sage-600 my-3" {...props} />
    ),
    code: ({ inline, className, children, ...props }) => {
      if (inline) {
        return (
          <code className="bg-sage-50 px-1 rounded text-xs font-mono" {...props}>
            {children}
          </code>
        );
      }
      return (
        <pre className="rounded-md p-3 overflow-auto bg-[#0b1226]" {...props}>
          <code className={className}>{children}</code>
        </pre>
      );
    },
    hr: () => <hr className="border-t border-sage-100 my-4" />,
  };

  return (
    <div className="relative">
      <style>{`
        .message-prose > *:first-child { margin-top: 0 !important; }
        .pp-cite {
  cursor: pointer;
  color: inherit;
  padding: 0 2px;}

/* Level 1 bullets */
  .pp-md ul { list-style-type: disc; }

  /* Level 2 bullets */
  .pp-md ul ul { list-style-type: circle; }

  /* Level 3 bullets */
  .pp-md ul ul ul { list-style-type: square; }

  /* spacing for nested lists */
  .pp-md ul, .pp-md ol { margin-bottom: 0.75rem; }
  .pp-md li { margin-bottom: 0.35rem; }
      `}</style>

      <div ref={containerRef} className="prose message-prose pp-md max-w-none prose-pre:bg-[#0b1226] prose-code:text-sage-900">

        <ReactMarkdown rehypePlugins={[rehypeRaw, rehypeHighlight]} remarkPlugins={[remarkGfm]} components={mdComponents}>
          {mdWithCites}
        </ReactMarkdown>
      </div>

      {tip.show && tip.items.length > 0 && (
        <div
          id="pp-cite-tooltip"
          style={{
            position: "fixed",
            left: tip.x,
            top: tip.y,
            transform: "translate(-50%, -100%)",
            zIndex: 60,
            maxWidth: 420,
          }}
          className="rounded-xl border border-sage-100 bg-white/95 shadow-card-sm p-3 text-sm"
          onMouseLeave={() => setTip((t) => ({ ...t, show: false }))}
        >
          <div className="space-y-2">
            {tip.items.map(({ n, meta }) => (
              <div key={n} className="leading-snug">
                <div className="text-sage-600 mb-1">[{n}]</div>
                <div className="whitespace-pre-wrap text-sage-800">
                  {(meta.preview || "No preview").slice(0, 300)}
                  {meta.preview && meta.preview.length > 300 ? "…" : ""}
                </div>
                {typeof meta.chunk_idx === "number" && (
                  <div className="mt-1 text-[10px] text-sage-600">
                    chunk #{meta.chunk_idx}
                    {meta.section_id != null ? ` · section ${meta.section_id}` : ""}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}


export default function MessageList() {
  const { currentSessionId, messages = {}, setAudioMessage } = useChat();
  const currentMessages = messages?.[currentSessionId] || [];
  const messagesEndRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [currentMessages]);

  const openComposerPicker = () => {
    window.dispatchEvent(new CustomEvent("open-file-picker"));
  };

  return (
    <div className="flex-1 pt-0 pb-2 sm:pt-0 sm:pb-3 px-2 sm:px-4 space-y-3">
      {/* inline scope adjustments for prose first-child and code wrapping */}
      <InlineProseAdjust />

      {currentMessages.length === 0 ? (
        <div className="min-h-[60vh] grid place-items-center text-center">
          <div className="space-y-5 w-full max-w-xl mx-auto">
            <div className="space-y-2">
              <div className="text-xl font-semibold text-sage-900">Start a conversation</div>
              <p className="text-sage-600">
                Upload a document or ask anything. I’ll use your files for context.
              </p>
            </div>

            <button
              onClick={openComposerPicker}
              className="w-full rounded-2xl border border-sage-100 bg-white/60 px-6 py-8 transition hover:bg-white/70"
              title="Upload document"
            >
              <div className="flex flex-col items-center gap-3">
                <div className="h-12 w-12 rounded-xl grid place-items-center border border-sage-100 bg-sage-50">
                  <UploadCloud size={22} />
                </div>
                <div className="space-y-1">
                  <div className="font-medium text-sage-900">Upload your document</div>
                  <div className="text-sm text-sage-600">
                    Click to choose a file (PDF, DOCX, TXT, MD)
                  </div>
                </div>
              </div>
            </button>
          </div>
        </div>
      ) : (
        currentMessages.map((msg, idx) => {
          const isUser = msg.role === "user";
          const isAssistant = msg.role === "assistant" || msg.role === "bot";
          const isOverview = msg.type === "overview";
          const isStatus = msg.type === "status";
          const isTyping = msg.type === "typing";
          const isSummary = msg.type === "summary";
          const isQA = msg.type === "qa";
          const rawText = msg.text ?? msg.content;
          const text = typeof rawText === "string" ? rawText : "";

          if (isOverview) {
            return (
              <div key={`ov-${idx}`} className="flex justify-center">
                <div className="w-full max-w-[1200px] mx-auto">
                  <OverviewCard overview={msg.content || msg.overview || {}} />
                </div>
              </div>
            );
          }

          if (isStatus) {
            const pct = Math.max(0, Math.min(100, Number(msg.progress || 0)));
            return (
              <div key={`st-${idx}`} className="flex justify-center">
                <div className="w-full max-w-[1200px] mx-auto border border-dashed border-sage-100 bg-sage-50/50 p-3 rounded-lg">
                  <div className="text-sm text-sage-600 mb-2">{msg.content || `Processing… ${pct}%`}</div>
                  <div className="h-2 w-full rounded bg-white/40 overflow-hidden">
                    <div
                      className="h-full transition-all duration-500 ease-out"
                      style={{
                        width: `${pct}%`,
                        background: "linear-gradient(90deg, oklch(0.55 0.12 155), oklch(0.52 0.16 168))",
                      }}
                    />
                  </div>
                </div>
              </div>
            );
          }

          if (isTyping) {
            return (
              <div key={`typing-${idx}`} className="flex justify-center">
                <div className="w-full max-w-[1200px] mx-auto">
                  <TypingBubble />
                </div>
              </div>
            );
          }

          if (isSummary) {
            return (
              <div key={`summary-${idx}`} className="flex justify-center">
                <div className="w-full max-w-[1200px] mx-auto rounded-xl border border-sage-100 p-4 bg-white/60 overflow-hidden box-border">
                  <SummaryViewer data={msg.content} />
                </div>
              </div>
            );
          }

          if (isQA) {
            const qa = msg.content || {};
            return (
              <div key={`qa-${idx}`} className="flex justify-center">
                <div className="w-full max-w-[1200px] mx-auto rounded-xl border border-sage-100 p-4 bg-white/60 overflow-hidden box-border">
                  <div className="mb-2 flex items-center gap-2">
                    <span className="text-xs px-2 py-1 rounded-full bg-sage-100 border border-sage-100 text-sage-700">
                      Answer
                    </span>
                    {qa.question ? (
                      <span className="text-sm text-sage-600 truncate">{qa.question}</span>
                    ) : null}
                  </div>
                  <SummaryViewer data={qa} />
                </div>
              </div>
            );
          }

          // default chat bubbles
          return (
            <div key={msg.id || msg._id || idx} className="flex justify-center group">
              <div
                className={`w-full max-w-[1200px] mx-auto flex ${isUser ? "justify-end" : "justify-start"}`}
              >
                <div
                  className={[
                    "rounded-2xl shadow-sm",
                    isUser
                      ? "bg-gradient-to-r from-sage-600 to-teal-600 text-white px-4 py-2 max-w-[60%]"
                      : "border border-sage-100 bg-sage-50 text-sage-800 px-4 py-3 max-w-[100%]",
                  ].join(" ")}
                >
                  {isAssistant ? (
                    <div className="message-prose prose max-w-none break-words whitespace-pre-wrap overflow-x-auto prose-pre:whitespace-pre overflow-hidden">
                      <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeHighlight]}>
                        {text}
                      </ReactMarkdown>
                      {!!setAudioMessage && (
                        <div className="mt-2">
                          <button
                            onClick={() => setAudioMessage(text)}
                            className="inline-flex items-center gap-1 text-xs py-1 px-2 rounded bg-sage-100 hover:bg-sage-100/90 border border-sage-100 transition text-sage-700"
                            title="Generate audio for this message"
                          >
                            <Volume2 size={14} /> Generate Audio
                          </button>
                        </div>
                      )}
                    </div>
                  ) : (
                    <span className="whitespace-pre-wrap break-words text-sage-900">{text}</span>
                  )}
                </div>
              </div>
            </div>
          );
        })
      )}
      <div ref={messagesEndRef} />
    </div>
  );
}
