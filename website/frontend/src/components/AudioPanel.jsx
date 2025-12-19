// src/components/AudioPanel.jsx
"use client";

import { useEffect } from "react";
import { useChat } from "../context/ChatContext";
import { Loader2, Play, ExternalLink } from "lucide-react";

export default function AudioPanel() {
  const {
    currentSessionId,
    getAudioState,
    generateAudio,
  } = useChat();

  const audio = getAudioState(currentSessionId);


  const disabled =
    !currentSessionId ||
    audio.status === "running" ||
    audio.status === "ready";

  return (
    <div className="h-full p-4 space-y-4 bg-sage-50/60 rounded-2xl">
      <h3 className="text-base font-semibold text-sage-900">Audio Response</h3>

      {!currentSessionId ? (
        <p className="text-sm text-sage-600">Select a session to generate audio.</p>
      ) : (
        <>
          {/* Primary action button */}
          <button
            onClick={() => generateAudio(currentSessionId)} // <-- POST first
            disabled={disabled}
            className={[
              "h-10 w-full rounded-lg text-white font-medium transition grid place-items-center",
              disabled
                ? "bg-gray-400 cursor-not-allowed opacity-70"
                : "bg-gradient-to-r from-sage-600 to-teal-600 hover:shadow-glow-sage",
            ].join(" ")}
          >
            {audio.status === "running" ? (
              <span className="inline-flex items-center gap-2">
                <Loader2 size={16} className="animate-spin" />
                Generating…
              </span>
            ) : audio.status === "ready" ? (
              "Audio Generated"
            ) : (
              <span className="inline-flex items-center gap-2">
                <Play size={16} />
                Generate Audio
              </span>
            )}
          </button>

          {/* Progress bar while generating */}
          {audio.status === "running" && (
            <div className="rounded-lg border border-sage-100 p-3 text-sm bg-white/60">
              <div className="h-2 bg-sage-100 rounded mb-2 overflow-hidden">
                <div
                  className="h-2 rounded transition-all duration-500 ease-out"
                  style={{
                    width: `${Math.max(5, audio.progress ?? 10)}%`,
                    background: "linear-gradient(90deg, oklch(0.55 0.12 155), oklch(0.52 0.16 168))",
                  }}
                />
              </div>
              <p className="text-sm text-sage-600">
                Generating…{" "}
                {typeof audio.progress === "number" ? `${audio.progress}%` : ""}
              </p>
            </div>
          )}

          {/* Error message (only if no audio URL) */}
          {audio.status === "error" && !audio.url && (
            <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-600">
              {audio.error || "Audio generation failed."}
            </div>
          )}

          {/* Final player when ready */}
          {audio.status === "ready" && audio.url && (
            <div className="rounded-xl border border-sage-100 bg-white/60 p-3 space-y-3">
              <audio controls src={audio.url} className="w-full rounded-lg" />
              <a
                href={audio.url}
                target="_blank"
                rel="noreferrer"
                className="h-10 w-full inline-flex items-center justify-center gap-2 rounded-lg border border-sage-100 hover:bg-sage-50 transition text-sage-700"
              >
                <ExternalLink size={16} />
                Open file
              </a>
              <p className="text-xs text-sage-600">
                One audio per session. Reopen this session any time to play it.
              </p>
            </div>
          )}

          {/* Idle info message */}
          {audio.status === "idle" && (
            <p className="text-sm text-sage-600">
              Click “Generate Audio” to produce a single audio file for this session.
            </p>
          )}
        </>
      )}
    </div>
  );
}
