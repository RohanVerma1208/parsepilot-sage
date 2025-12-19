"use client";

import { Menu, Volume2 } from "lucide-react";
import { useChat } from "../context/ChatContext";

export default function ChatHeader({ onToggleSidebar, onToggleAudioPanel, audioPanelOpen }) {
  const { sessions, currentSessionId } = useChat();
  const currentSession =
    sessions.find((s) => s.id === currentSessionId || s.session_id === currentSessionId) || {};

  return (
    <div className="h-12 flex items-center justify-between bg-white/70 backdrop-blur-sm border-b border-sage-100 rounded-t-xl px-2 sm:px-3">
      {/* Left: Sidebar toggle + Title */}
      <div className="flex items-center gap-3">
        <button
          onClick={onToggleSidebar}
          className="p-2 rounded-lg hover:bg-sage-100 transition text-sage-700"
          title="Toggle sidebar"
        >
          <Menu size={18} />
        </button>
        <h2 className="text-base font-semibold tracking-tight text-sage-900">
          {currentSession?.title || "Chat"}
        </h2>
      </div>

      {/* Right: Audio panel toggle */}
      <button
        onClick={onToggleAudioPanel}
        className={[
          "p-2 rounded-lg transition flex items-center justify-center",
          audioPanelOpen
            ? "bg-gradient-to-r from-sage-600 to-teal-600 text-white hover:brightness-110 shadow-sm"
            : "hover:bg-sage-100 text-sage-700",
        ].join(" ")}
        title={audioPanelOpen ? "Hide audio panel" : "Show audio panel"}
      >
        <Volume2 size={18} />
      </button>
    </div>
  );
}
