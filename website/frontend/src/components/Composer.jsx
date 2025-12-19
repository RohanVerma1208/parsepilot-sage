// src/components/Composer.jsx
"use client";

import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useChat } from "../context/ChatContext";
import { ChatAPI } from "../lib/chatApi";
import { Send, Paperclip, Loader2 } from "lucide-react";
import toast from "react-hot-toast";

export default function Composer({ disabled = false }) {
  const {
    currentSessionId,
    appendMessages,
    addSessionAndActivate,
    startOverviewPolling,
    // QA controls
    runQA,
    qaRunningFor,
    // Optional: lock composer during summarization too
    summarizingFor,
  } = useChat();

  const [input, setInput] = useState("");
  const [uploading, setUploading] = useState(false);
  const [sending, setSending] = useState(false);

  const textareaRef = useRef(null);
  const fileInputRef = useRef(null);
  const navigate = useNavigate();

  // Allow other components to open the file picker
  useEffect(() => {
    const openPicker = () => fileInputRef.current?.click();
    window.addEventListener("open-file-picker", openPicker);
    return () => window.removeEventListener("open-file-picker", openPicker);
  }, []);

  // Prefill messages (from quick chips)
  useEffect(() => {
    const handler = (e) => {
      const text = e.detail || "";
      setInput((prev) => (prev ? prev + "\n" + text : text));
      textareaRef.current?.focus();
      autosize();
    };
    window.addEventListener("prefill-composer", handler);
    return () => window.removeEventListener("prefill-composer", handler);
  }, []);

  // Auto-resize textarea
  const autosize = () => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    const next = Math.min(el.scrollHeight, 5 * 24 + 24);
    el.style.height = next + "px";
  };
  useEffect(() => autosize(), [input]);

  // Block input if something is running
  const blocked =
    disabled ||
    uploading ||
    sending ||
    (qaRunningFor && qaRunningFor === currentSessionId) ||
    (summarizingFor && summarizingFor === currentSessionId);

  // ----------------------------------------------------------
  // Text sending → triggers QA flow
  // ----------------------------------------------------------
  const handleSend = async () => {
    console.log("[Composer] handleSend", { input, currentSessionId, blocked });
    if (!input.trim()) return;
    if (!currentSessionId) {
      toast.error("Please upload a document first.");
      return;
    }
    if (blocked) return;

    const userMsg = {
      id: `user-${Date.now()}`,
      role: "user",
      content: input,
      timestamp: new Date().toISOString(),
    };

    appendMessages(currentSessionId, [userMsg]);
    setSending(true);

    try {
      await runQA(currentSessionId, input); // trigger QA pipeline
    } catch (err) {
      console.error("QA error:", err);
      toast.error("Failed to generate answer.");
    } finally {
      setSending(false);
      setInput("");
      textareaRef.current?.focus();
      autosize();
    }
  };

  const handleKeyDown = (e) => {
    if (blocked) return;
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  // ----------------------------------------------------------
  // File upload handler
  // ----------------------------------------------------------
  const handleChooseFile = () => {
    if (blocked) return;
    fileInputRef.current?.click();
  };

  const handleFileChange = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);

    try {
      const data = await ChatAPI.uploadDoc(file);
      const sessionId = data?.sessionId;
      const title = data?.title || file.name;
      const status = data?.status || "processing";

      if (!sessionId) throw new Error("Upload succeeded but no sessionId returned");

      // Seed a status message and activate the new session
      addSessionAndActivate(
        { id: sessionId, title, status },
        [
          {
            role: "system",
            type: "status",
            content: `Processing “${title}”… 0%`,
            progress: 0,
            timestamp: new Date().toISOString(),
          },
        ]
      );

      startOverviewPolling(sessionId);
      navigate(`/chat/${sessionId}`);
      toast.success(`Started processing: ${title}`);
    } catch (err) {
      toast.error(
        err?._friendly || err?.response?.data?.detail || err.message || "Upload failed"
      );
      console.error("Upload failed:", err);
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  // ----------------------------------------------------------
  // UI
  // ----------------------------------------------------------
  const placeholder = blocked
    ? qaRunningFor
      ? "Generating answer… please wait"
      : summarizingFor
      ? "Summarizing… please wait"
      : "Please wait…"
    : "Type your question (Shift+Enter = newline) • or upload a document";

  return (
    <div
      className={[
        "rounded-2xl border border-sage-100 bg-white/90 px-3 py-2 shadow-card-sm",
        blocked ? "opacity-90" : "",
      ].join(" ")}
    >
      <div className="flex items-end gap-3">
        {/* Upload button */}
        <button
          onClick={handleChooseFile}
          className="h-10 w-10 shrink-0 rounded-xl border border-sage-100 grid place-items-center hover:bg-sage-50 transition disabled:opacity-60"
          title={blocked ? "Unavailable during processing" : "Upload document"}
          disabled={blocked}
        >
          {uploading ? <Loader2 className="animate-spin" size={18} /> : <Paperclip size={18} />}
        </button>

        {/* Hidden input */}
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.doc,.docx,.txt,.md"
          className="hidden"
          onChange={handleFileChange}
          disabled={blocked}
        />

        {/* Textarea */}
        <textarea
          ref={textareaRef}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          className="flex-1 resize-none bg-transparent outline-none placeholder:text-sage-500 text-sage-900 px-2 py-2 disabled:cursor-not-allowed"
          rows={1}
          disabled={blocked}
        />

        {/* Send button */}
        <button
          onClick={handleSend}
          className={[
            "h-10 w-10 shrink-0 rounded-xl text-white grid place-items-center transition shadow",
            blocked ? "bg-gray-400 opacity-60 cursor-not-allowed" : "bg-gradient-to-r from-sage-600 to-teal-600 hover:shadow-glow-sage",
          ].join(" ")}
          title={blocked ? "Processing…" : "Send question (Enter)"}
          disabled={blocked}
        >
          {sending ? <Loader2 className="animate-spin" size={18} /> : <Send size={18} />}
        </button>
      </div>
    </div>
  );
}
