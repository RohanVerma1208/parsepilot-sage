"use client";

import React, { useState } from "react";
import { useChat } from "../context/ChatContext";
import { Plus, Edit2, Trash2, X } from "lucide-react";
import { useNavigate } from "react-router-dom";

export default function Sidebar({ onClose }) {
  const {
    sessions = [],
    currentSessionId = null,
    createSession = () => {},
    deleteSession = () => {},
    renameSession = () => {},
    selectSession = () => {},
  } = useChat();

  const navigate = useNavigate();

  const [renamingId, setRenamingId] = useState(null);
  const [newName, setNewName] = useState("");

  const handleRename = (id, oldName) => {
    setRenamingId(id);
    setNewName(oldName || "");
  };

  const saveRename = (id) => {
    const t = newName.trim();
    if (t) renameSession(id, t);
    setRenamingId(null);
  };

  const handleSelect = (id) => {
    if (renamingId) return;
    selectSession(id); // update context
    navigate(`/chat/${id}`); // navigate to correct URL
    onClose?.(); // close sidebar on mobile
  };

  return (
    <div className="flex h-full flex-col bg-sage-50/70 backdrop-blur-sm">
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-sage-100 bg-white/80">
        <h1 className="text-lg font-semibold tracking-tight text-sage-900">SAGE</h1>
        {onClose && (
          <button
            onClick={onClose}
            className="md:hidden p-1 rounded-lg hover:bg-sage-100 transition"
            aria-label="Close sidebar"
            title="Close"
          >
            <X size={18} />
          </button>
        )}
      </div>

      {/* New Chat (upload-trigger placeholder) */}
      <div className="p-4 pt-3">
        <button
          onClick={createSession}
          className="w-full h-10 rounded-xl bg-gradient-to-r from-sage-600 to-teal-600 text-white font-medium hover:shadow-glow-sage transition shadow-sm"
          title="New chat"
        >
          <span className="inline-flex items-center gap-2 justify-center">
            <Plus size={18} /> New Chat
          </span>
        </button>
      </div>

      {/* Sessions */}
      <div className="flex-1 overflow-auto px-3 pb-4 space-y-2">
        {sessions.length === 0 ? (
          <p className="text-center text-sage-600 py-6 text-sm">No chats yet</p>
        ) : (
          sessions.map((s) => {
            // Backend provides session_id (the true session to open).
            // Fallbacks keep UI stable if shape differs temporarily.
            const sid = s.session_id || s.sessionId || s.id || s._id || "";
            const key = s.id || s._id || sid || s.title;
            const active = currentSessionId === sid;
            const title = s.title || "Untitled";

            return (
              <div
                key={key}
                onClick={() => handleSelect(sid)}
                className={[
                  "group flex items-center gap-2 px-3 py-2 rounded-lg transition cursor-pointer select-none",
                  active
                    ? "bg-gradient-to-r from-sage-600 to-teal-600 text-white shadow-sm"
                    : "bg-white/60 border border-sage-100 text-sage-800 hover:bg-sage-50",
                ].join(" ")}
              >
                {renamingId === sid ? (
                  <input
                    autoFocus
                    type="text"
                    value={newName}
                    onChange={(e) => setNewName(e.target.value)}
                    onBlur={() => saveRename(sid)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") saveRename(sid);
                      if (e.key === "Escape") setRenamingId(null);
                    }}
                    className="flex-1 h-8 rounded-md bg-transparent border border-sage-200 px-2 text-sm focus:outline-none focus:ring-2 focus:ring-sage-600"
                  />
                ) : (
                  <>
                    <span className="flex-1 truncate text-sm">{title}</span>
                    <div className="hidden group-hover:flex items-center gap-1">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleRename(sid, title);
                        }}
                        className={[
                          "p-1 rounded hover:bg-sage-100 transition",
                          active ? "text-white/90" : "text-sage-700",
                        ].join(" ")}
                        title="Rename"
                      >
                        <Edit2 size={14} />
                      </button>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          deleteSession(sid);
                        }}
                        className={[
                          "p-1 rounded transition",
                          active ? "text-white/90 hover:bg-white/10" : "text-red-500 hover:bg-red-50",
                        ].join(" ")}
                        title="Delete"
                      >
                        <Trash2 size={14} />
                      </button>
                    </div>
                  </>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
