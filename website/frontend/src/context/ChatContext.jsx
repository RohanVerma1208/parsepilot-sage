// src/context/ChatContext.jsx
import React, {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { ChatAPI } from "../lib/chatApi";

const ChatCtx = createContext(null);
const TYPING_ID = "__typing__";

export function ChatProvider({ children }) {
  // --- Active session ---
  const [currentSessionId, _setCurrentSessionId] = useState(
    () => localStorage.getItem("pp_last_session") || null
  );

  // --- Data states ---
  const [sessions, setSessions] = useState([]);
  const [loadingSessions, setLoadingSessions] = useState(false);
  const [sessionsError, setSessionsError] = useState(null);
  const [messages, setMessages] = useState({});
  const [audioMessage, setAudioMessage] = useState(null); // kept for your old per-message TTS UI (unused by session-audio)

  // NEW: summarizer state
  const [summarizingFor, setSummarizingFor] = useState(null);
  // NEW (QA): track which session is running QA
  const [qaRunningFor, setQaRunningFor] = useState(null);

  // --- Pollers registry ---
  const pollersRef = useRef({});        // overview pollers
  const audioPollersRef = useRef({});   // NEW: audio status pollers

  // --- Session-level audio state (one per session) ---
  const [audioBySession, setAudioBySession] = useState(() => ({}));
  const getAudioState = (sid) =>
    audioBySession[sid] || { status: "idle", progress: null, url: null, error: null, id: null, meta: {} };

  const setAudioState = (sid, patch) =>
    setAudioBySession((prev) => ({
      ...prev,
      [sid]: { ...getAudioState(sid), ...patch },
    }));

  // --- Helpers for localStorage persistence ---
  const setCurrentSessionId = (id) => {
    _setCurrentSessionId(id);
    if (id) localStorage.setItem("pp_last_session", id);
    else localStorage.removeItem("pp_last_session");
  };
  const selectSession = (id) => setCurrentSessionId(id);

  // --- Fetch session list ---
  const refreshSessions = async () => {
    try {
      setLoadingSessions(true);
      setSessionsError(null);
      const data = await ChatAPI.listSessions();

      const norm = Array.isArray(data)
        ? data.map((d) => ({
            id: d._id || d.id || d.session_id || "",
            title: d.title || "Untitled",
            status: d.status || "done",
            created_at: d.created_at || d.createdAt,
            updated_at: d.updated_at || d.updatedAt,
            ...d,
          }))
        : [];

      setSessions(norm);

      // auto-select last session if none selected
      if (!currentSessionId && norm.length) {
        setCurrentSessionId(norm[0].id);
      }
    } catch (e) {
      console.error("[ChatContext] refreshSessions error:", e);
      setSessionsError(e?.message || "Failed to load sessions");
    } finally {
      setLoadingSessions(false);
    }
  };

  // --- Create Session (placeholder for upload-based flow) ---
  const createSession = async () => {
    alert("Upload a document to create a new chat session.");
  };

  // normalize helper used in delete/rename comparisons
  const getSid = (s) => s.session_id || s.sessionId || s.id || s._id || "";

  // DELETE (optimistic, no full refresh)
  const deleteSession = async (id) => {
    const prev = sessions;
    setSessions(prev.filter((s) => getSid(s) !== id));

    try {
      await ChatAPI.remove(id);
      // drop messages cache & poller
      setMessages((m) => {
        const copy = { ...m };
        delete copy[id];
        return copy;
      });
      stopOverviewPolling(id);
      stopAudioPolling(id); // NEW
      setAudioBySession((m) => {
        const c = { ...m };
        delete c[id];
        return c;
      });
      if (currentSessionId === id) setCurrentSessionId(null);
    } catch (e) {
      console.error("deleteSession failed:", e);
      setSessions(prev); // rollback
    }
  };

  // RENAME (optimistic, then confirm)
  const renameSession = async (id, title) => {
    const trimmed = (title || "").trim();
    if (!trimmed) return;

    const prev = sessions;
    // optimistic patch
    setSessions(prev.map((s) => (getSid(s) === id ? { ...s, title: trimmed } : s)));

    try {
      await ChatAPI.rename(id, trimmed);
      // bump updated_at locally (optional UX)
      setSessions((cur) =>
        cur.map((s) => (getSid(s) === id ? { ...s, updated_at: new Date().toISOString() } : s))
      );
    } catch (e) {
      console.error("renameSession failed:", e);
      setSessions(prev); // rollback
    }
  };

  const ensureOverviewOnLoad = async (sessionId) => {
    if (!sessionId) return;

    // If we already have an overview message for this session, skip
    const existing = messages[sessionId] || [];
    const hasOv = existing.some((m) => m.type === "overview");
    if (hasOv) return;

    try {
      const st = await ChatAPI.getStatus(sessionId);
      const status = (st?.status || "").toLowerCase();

      if (["ready", "done", "completed"].includes(status)) {
        // fetch overview.json and insert it into messages
        const obj = await ChatAPI.getOverview(sessionId);
        if (obj) applyOverview(sessionId, obj);
        return;
      }

      if (status === "processing") {
        // no status message in memory after refresh? seed one
        upsertStatusMessage(sessionId, st?.progress ?? 0);
        startOverviewPolling(sessionId);
        return;
      }

      if (status === "error" || status === "failed") {
        upsertStatusMessage(sessionId, 0, "Processing failed.");
      }
    } catch (e) {
      console.error("[ensureOverviewOnLoad] error:", e);
    }
  };

  // --- Messages + Overview Logic ---
  const addSessionAndActivate = (session, firstMessages = []) => {
    const id = session?.id || session?._id || session?.session_id;
    if (!id) return;

    setSessions((prev) => {
      const exists = prev.some((s) => (s.id || s._id || s.session_id) === id);
      const base = {
        id,
        title: session.title || "Untitled",
        status: session.status || "done",
        created_at: session.created_at || session.createdAt,
      };
      return exists
        ? prev.map((s) =>
            (s.id || s._id || s.session_id) === id ? { ...s, ...base } : s
          )
        : [base, ...prev];
    });

    setMessages((prev) => ({
      ...prev,
      [id]: firstMessages.length ? firstMessages : prev[id] || [],
    }));

    setCurrentSessionId(id);
  };

  const appendMessages = (id, newMsgs) => {
    if (!id || !newMsgs?.length) return;
    setMessages((prev) => {
      const old = prev[id] || [];
      return { ...prev, [id]: [...old, ...newMsgs] };
    });
  };

 const applyOverview = (sessionId, overviewObj) => {
  const { representatives, ...rest } = overviewObj || {};
  setMessages((prev) => {
    const old = prev[sessionId] || [];

    // remove any previous overview/status so we re-insert fresh
    const others = old.filter((m) => m.type !== "overview" && m.type !== "status");

    const overviewMsg = {
      id: `overview-${Date.now()}`,
      role: "system",
      type: "overview",
      content: rest,
      // assign a special createdAt so sorting can still be deterministic
      createdAt: new Date().toISOString(),
      timestamp: new Date().toISOString(),
    };

    // Put overview first, then everything else (status handling done separately)
    return { ...prev, [sessionId]: [overviewMsg, ...others] };
  });
};

const upsertStatusMessage = (sessionId, progress, title) => {
  setMessages((prev) => {
    const old = prev[sessionId] || [];

    // find overview (if present) and remove any existing status
    const overview = old.find((m) => m.type === "overview");
    const rest = old.filter((m) => m.type !== "status" && m.type !== "overview");

    const pct = Math.max(0, Math.min(100, Number(progress || 0)));
    const statusMsg = {
      id: `status-${sessionId}`,
      role: "system",
      type: "status",
      progress: pct,
      content: `Processing${title ? ` “${title}”` : ""}… ${pct}%`,
      createdAt: new Date().toISOString(),
      timestamp: new Date().toISOString(),
    };

    // Compose: overview (if any) -> status -> rest
    const composed = overview ? [overview, statusMsg, ...rest] : [statusMsg, ...rest];
    return { ...prev, [sessionId]: composed };
  });
};

  // --- Summarizer helpers ---
  const hasOverview = (sid) => (messages[sid] || []).some((m) => m.type === "overview");
  const hasSummary =  (sid) => (messages[sid] || []).some((m) => m.type === "summary");

  const showTyping = (sid, label = "Generating summary…") => {
    setMessages((prev) => {
      const list = prev[sid] || [];
      if (list.some((m) => m.id === TYPING_ID)) return prev; // no dupes
      return {
        ...prev,
        [sid]: [...list, { id: TYPING_ID, role: "system", type: "typing", content: label }],
      };
    });
  };

  const hideTyping = (sid) => {
    setMessages((prev) => {
      const list = prev[sid] || [];
      return { ...prev, [sid]: list.filter((m) => m.id !== TYPING_ID) };
    });
  };

  const appendSummary = (sid, summaryObj) => {
    setMessages((prev) => {
      const list = prev[sid] || [];
      return {
        ...prev,
        [sid]: [
          ...list,
          {
            id: `summary-${Date.now()}`,
            role: "system",
            type: "summary",
            content: summaryObj, // expects { final_markdown, citations_index, ... }
            timestamp: new Date().toISOString(),
          },
        ],
      };
    });
  };

  // Public: run summarizer
  const runSummarizer = async (sessionId, { demo = false, demoJson = null } = {}) => {
    if (!sessionId) return;
    if (summarizingFor) return; // avoid double-run
    setSummarizingFor(sessionId);
    showTyping(sessionId);

    try {
      await ChatAPI.startSummarizer(sessionId, { demo, demoJson });

      // poll until summary.json is available
      let tries = 0;
      const maxTries = 900;
      while (tries < maxTries) {
        await new Promise((r) => setTimeout(r, 2000));
        tries += 1;
        try {
          const res = await ChatAPI.getSummary(sessionId);
          if (res && res.final_markdown) {
            hideTyping(sessionId);
            appendSummary(sessionId, res);
            break;
          }
        } catch {
          // 404 not ready yet; keep polling
        }
      }
    } catch (e) {
      console.error("runSummarizer failed:", e);
      hideTyping(sessionId);
    } finally {
      setSummarizingFor(null);
    }
  };

  // --- QA helpers (mirror Summary) ---
  const appendQA = (sid, qaObj) => {
    setMessages((prev) => {
      const list = prev[sid] || [];
      return {
        ...prev,
        [sid]: [
          ...list,
          {
            id: `qa-${Date.now()}`,
            role: "system",
            type: "qa",
            content: qaObj,
            timestamp: new Date().toISOString(),
          },
        ],
      };
    });
  };

  const runQA = async (sessionId, question, { intervalMs = 1200, maxTries = 90 } = {}) => {
    if (!sessionId || !question?.trim()) return;
    if (qaRunningFor) return; // avoid double-run
    setQaRunningFor(sessionId);
    showTyping(sessionId, "Answering…");

    try {
      const start = await ChatAPI.startQA(sessionId, { question });

      let qa = start?.qa?.final_markdown ? start.qa : null;
      if (!qa) {
        let tries = 0;
        while (tries < maxTries) {
          await new Promise((r) => setTimeout(r, intervalMs));
          tries += 1;
          const res = await ChatAPI.getQA(sessionId);
          if (res?.final_markdown) {
            qa = res;
            break;
          }
        }
      }

      hideTyping(sessionId);
      if (qa?.final_markdown) {
        appendQA(sessionId, qa);
      } else {
        appendQA(sessionId, {
          question,
          final_markdown: "_No answer available yet. Please try again._",
          citations_index: {},
        });
      }
    } catch (e) {
      console.error("[runQA] failed:", e);
      hideTyping(sessionId);
    } finally {
      setQaRunningFor(null);
    }
  };
const refreshMessages = async (sessionId) => {
  if (!sessionId) return null;
  try {
    const remote = await ChatAPI.getMessages(sessionId, 50);
    const normRemote = Array.isArray(remote)
      ? remote.map((m) => ({
          id: m.id || m._id || `m-${Math.random().toString(36).slice(2)}`,
          role: m.role || "assistant",
          type: m.type || "message",
          content: m.content ?? m.text ?? "",
          meta: m.meta || {},
          createdAt: m.created_at || m.createdAt || new Date().toISOString(),
        }))
      : [];

    // Directly replace the session messages with the backend messages (ascending)
    setMessages((prev) => {
      const ordered = [...normRemote].sort((a, b) => {
        return new Date(a.createdAt).getTime() - new Date(b.createdAt).getTime();
      });
      return { ...prev, [sessionId]: ordered };
    });

    return normRemote;
  } catch (err) {
    console.error("[refreshMessages] failed", err);
    return null;
  }
};



  // --- Polling Logic (overview) ---
  const stopOverviewPolling = (sessionId) => {
    const t = pollersRef.current[sessionId];
    if (t) {
      clearInterval(t);
      delete pollersRef.current[sessionId];
    }
  };

  const startOverviewPolling = (
    sessionId,
    { intervalMs = 1500, maxMs = 60000 } = {}
  ) => {
    if (!sessionId) return;
    if (pollersRef.current[sessionId]) return;

    const startedAt = Date.now();
    const tick = async () => {
      try {
        const st = await ChatAPI.getStatus(sessionId);
        const rawStatus = (st?.status || "").toLowerCase();
        const isProcessing = rawStatus === "processing";
        const isDone = ["ready", "done", "completed"].includes(rawStatus);

        if (isProcessing) {
          const sMeta = sessions.find(
            (s) => (s.id || s._id || s.session_id) === sessionId
          );
          upsertStatusMessage(sessionId, st?.progress ?? 0, sMeta?.title);
          if (Date.now() - startedAt > maxMs) {
            stopOverviewPolling(sessionId);
          }
          return;
        }

        if (isDone) {
          const res = await ChatAPI.getOverview(sessionId);
          if (res) applyOverview(sessionId, res);
          stopOverviewPolling(sessionId);
          return;
        }

        if (rawStatus === "error" || rawStatus === "failed") {
          upsertStatusMessage(sessionId, 0, "Processing failed.");
          stopOverviewPolling(sessionId);
        }
      } catch (e) {
        console.error("poll tick error:", e);
        stopOverviewPolling(sessionId);
      }
    };

    tick();
    pollersRef.current[sessionId] = setInterval(tick, intervalMs);
  };

  // --- AUDIO: pollers ---
  const stopAudioPolling = (sessionId) => {
    const t = audioPollersRef.current[sessionId];
    if (t) {
      clearInterval(t);
      delete audioPollersRef.current[sessionId];
    }
  };

  const startAudioPolling = (sessionId, { intervalMs = 2000 } = {}) => {
    if (!sessionId) return;
    if (audioPollersRef.current[sessionId]) return;

    const tick = async () => {
      try {
        const s = await ChatAPI.getAudioStatus(sessionId);
        if (s.status === "running") {
          setAudioState(sessionId, { status: "running", progress: s.progress ?? null, error: null, meta: s.meta });
          return;
        }
        if (s.status === "ready") {
          setAudioState(sessionId, { status: "ready", url: s.url, progress: 100, error: null, meta: s.meta });
          stopAudioPolling(sessionId);
          return;
        }
        if (s.status === "error") {
          setAudioState(sessionId, { status: "error", error: s.error || "Audio generation failed" });
          stopAudioPolling(sessionId);
          return;
        }
        // idle or unknown → stop polling
        stopAudioPolling(sessionId);
      } catch (e) {
        console.error("[audio poll] error:", e);
        stopAudioPolling(sessionId);
      }
    };

    tick();
    audioPollersRef.current[sessionId] = setInterval(tick, intervalMs);
  };

  // Public: start session audio (guarded one-per-session)
  const generateAudio = async (sessionId) => {
  if (!sessionId) return;
  const cur = getAudioState(sessionId);
  if (cur.status === "running" || cur.status === "ready") return;

  try {
    setAudioState(sessionId, { status: "running", progress: 0, error: null });
    const res = await ChatAPI.startAudio(sessionId);   // <-- POST first
    if (!res?.started) {
      setAudioState(sessionId, { status: "error", error: "Failed to start audio." });
      return;
    }
    setAudioState(sessionId, { id: res.audio_id, status: "running" });
    startAudioPolling(sessionId);                      // <-- then GET polls
  } catch (e) {
    setAudioState(sessionId, { status: "error", error: e?.message || "Failed to start audio." });
  }
};


  // Public: hydrate on session enter / refresh
  const ensureAudioOnLoad = async (sessionId) => {
    if (!sessionId) return;
    try {
      const s = await ChatAPI.getAudioStatus(sessionId);
      if (s.status === "ready") {
        setAudioState(sessionId, { status: "ready", url: s.url, progress: 100, error: null, meta: s.meta, id: s.audio_id });
        stopAudioPolling(sessionId);
        return;
      }
      if (s.status === "running") {
        setAudioState(sessionId, { status: "running", progress: s.progress ?? null, error: null, meta: s.meta, id: s.audio_id });
        startAudioPolling(sessionId);
        return;
      }
      if (s.status === "error") {
        setAudioState(sessionId, { status: "error", error: s.error || "Audio generation failed" });
        stopAudioPolling(sessionId);
        return;
      }
      // idle/no job
      setAudioState(sessionId, { status: "idle", url: null, progress: null, error: null, meta: {} });
      stopAudioPolling(sessionId);
    } catch (e) {
      console.error("[ensureAudioOnLoad] audio error:", e);
    }
  };

  // --- Load sessions on mount ---
  useEffect(() => {
    refreshSessions();
  }, []);

 useEffect(() => {
  if (!currentSessionId) return;

  // 1) refresh persisted chat messages (preserves overview/status/summary)
  refreshMessages(currentSessionId).catch((e) =>
    console.error("[refreshMessages] error on session switch:", e)
  );

  // 2) hydrate overview and audio as before
  ensureAudioOnLoad(currentSessionId);

  // cleanup old intervals automatically handled by stop* when needed
}, [currentSessionId]);

  // --- Context value ---
  const value = useMemo(
    () => ({
      currentSessionId,
      setCurrentSessionId,
      selectSession,

      sessions,
      loadingSessions,
      sessionsError,
      refreshSessions,
      refreshMessages,
      createSession,
      deleteSession,
      renameSession,

      messages,
      setMessages,
      addSessionAndActivate,
      appendMessages,
      applyOverview,
      upsertStatusMessage,

      startOverviewPolling,
      stopOverviewPolling,
      ensureOverviewOnLoad,

      // NEW: summarizer bits
      summarizingFor,
      hasOverview,
      hasSummary,
      runSummarizer,

      // NEW (QA)
      qaRunningFor,
      appendQA,
      runQA,

      // Legacy per-message TTS (kept)
      audioMessage,
      setAudioMessage,

      // NEW: session audio
      getAudioState,
      generateAudio,
      ensureAudioOnLoad,
    }),
    [
      currentSessionId,
      sessions,
      loadingSessions,
      sessionsError,
      messages,
      summarizingFor,
      qaRunningFor,
      audioMessage,
      audioBySession,
      refreshMessages,
    ]
  );

  return <ChatCtx.Provider value={value}>{children}</ChatCtx.Provider>;
}

export function useChat() {
  return useContext(ChatCtx);
}
