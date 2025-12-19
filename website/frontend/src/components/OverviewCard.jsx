"use client";

import React from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export default function OverviewCard({ overview }) {
  // Normalize: allow string or object
  const data =
    overview && typeof overview === "object"
      ? overview
      : { overview: String(overview ?? "") };

  // Explicitly drop representatives if it sneaks in
  const { representatives, overview: summary = "", title, topics = [], ...rest } =
    data || {};

  // Helper to render arrays of strings as chips or bullets
  const renderStringArray = (arr) => {
    if (!Array.isArray(arr) || arr.length === 0) return null;
    return (
      <ul className="mt-2 list-disc pl-5 space-y-1">
        {arr.map((it, i) => (
          <li key={i} className="text-sm text-sage-700">
            {it}
          </li>
        ))}
      </ul>
    );
  };

  // Collect any other arrays-of-strings to show (e.g., keywords, headings, etc.)
  const extraLists = Object.entries(rest).filter(
    ([_, v]) => Array.isArray(v) && v.every((x) => typeof x === "string")
  );

  return (
    <div className="w-full rounded-xl border border-sage-100 bg-white/60 p-4 sm:p-5 shadow-card-sm">
      {/* Title */}
      {title ? (
        <h3 className="text-lg font-semibold mb-2 text-sage-900">{title}</h3>
      ) : (
        <h3 className="text-lg font-semibold mb-2 text-sage-900">Document Overview</h3>
      )}

      {/* Summary (markdown-friendly) */}
      {summary ? (
        <div className="prose max-w-none prose-pre:bg-[#0b1226] prose-code:text-sage-900 text-sage-700">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{summary}</ReactMarkdown>
        </div>
      ) : (
        <p className="text-sage-600">No summary available.</p>
      )}

      {/* Topics */}
      {Array.isArray(topics) && topics.length > 0 && (
        <div className="mt-4">
          <div className="text-sm font-medium mb-1 text-sage-900">Topics</div>
          {renderStringArray(topics)}
        </div>
      )}

      {/* Extra lists (e.g., keywords) */}
      {extraLists.map(([key, arr]) => (
        <div key={key} className="mt-4">
          <div className="text-sm font-medium mb-1 capitalize text-sage-900">{key}</div>
          {renderStringArray(arr)}
        </div>
      ))}
    </div>
  );
}
