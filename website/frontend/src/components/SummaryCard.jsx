"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import rehypeRaw from "rehype-raw"; // allow our injected <sup> tags
import "highlight.js/styles/atom-one-dark.css";

/**
 * summary = {
 *   final_markdown: string,
 *   citations_index: { "1": { preview: "...", chunk_idx: 12, section_id?: 3 }, ... }
 * }
 */
export default function SummaryCard({ summary }) {
  const containerRef = useRef(null);
  const [tip, setTip] = useState({ show: false, x: 0, y: 0, items: [] });

  const { final_markdown = "", citations_index = {} } = summary || {};

  // Wrap [1] or [1,2,3] into <sup class="pp-cite" data-cites="1,2,3">[...]</sup>
  const htmlEnabledMarkdown = useMemo(() => {
    const rx = /\[(\d+(?:,\s*\d+)*)\]/g; // [1] or [1, 2,3]
    return final_markdown.replace(rx, (m, group) => {
      const nums = group.replace(/\s+/g, "");
      return `<span class="pp-cite" data-cites="${nums}">${m}</span>`;

    });
  }, [final_markdown]);

  // Delegated hover for any .pp-cite
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const onEnter = (e) => {
      const cite = e.target.closest(".pp-cite");
      if (!cite) return;

      const nums = (cite.getAttribute("data-cites") || "").split(",").filter(Boolean);
      const items = nums
        .map((n) => ({ n, meta: citations_index[n] }))
        .filter((x) => x.meta);

      const rect = cite.getBoundingClientRect();
      setTip({
        show: true,
        x: rect.left + rect.width / 2,
        y: rect.top - 8, // above the marker
        items,
      });
    };

    const onLeave = (e) => {
      if (e.relatedTarget && e.relatedTarget.closest?.("#pp-cite-tooltip")) return;
      setTip((t) => ({ ...t, show: false }));
    };

    el.addEventListener("mouseover", onEnter);
    el.addEventListener("mouseout", onLeave);
    return () => {
      el.removeEventListener("mouseover", onEnter);
      el.removeEventListener("mouseout", onLeave);
    };
  }, [citations_index]);

  // Hide tooltip if user scrolls
  useEffect(() => {
    const onScroll = () => setTip((t) => ({ ...t, show: false }));
    window.addEventListener("scroll", onScroll, true);
    return () => window.removeEventListener("scroll", onScroll, true);
  }, []);

  // Custom mapping for markdown -> styled elements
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
    hr: () => <hr className="border-t border-sage-100 my-4" />,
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
  };

  return (
    <div className="relative">
      {/* scoped small css to fix first-child spacing & citation marker */}
      <style>{`
        .pp-first-reset > *:first-child { margin-top: 0 !important; }
        .pp-cite {
  cursor: pointer;
  padding: 0 2px;
  color: inherit;
}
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

      <div ref={containerRef} className="prose max-w-none pp-first-reset pp-md text-sage-700">

        <ReactMarkdown
          rehypePlugins={[rehypeRaw, rehypeHighlight]}
          remarkPlugins={[remarkGfm]}
          components={mdComponents}
        >
          {htmlEnabledMarkdown}
        </ReactMarkdown>
      </div>

      {/* Tooltip */}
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
                  {meta.preview?.slice(0, 300) || "No preview"}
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
