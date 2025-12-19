// src/lib/chatApi.js
import api from "../api";

// Chat + Pipeline API
export const ChatAPI = {
  // --- Session Management ---
  listSessions: () => api.get("/chat/sessions").then((r) => r.data),
  newSession: () => api.post("/chat/new").then((r) => r.data),
  rename: (id, title) =>
    api.patch(`/chat/${id}/rename`, { title }).then((r) => r.data),
  remove: (id) => api.delete(`/chat/${id}/delete`).then((r) => r.data),

  // --- Chat Messaging (legacy manual messages) ---
 getMessages: async (sessionId, limit = 20) => {
  const res = await api.get(`/chat/sessions/${sessionId}/messages?limit=${limit}`);
  return res.data?.messages || [];  // ✅ return array directly
},

  sendMessage: (sessionId, text) =>
    api.post("/chat/send", { sessionId, text }).then((r) => r.data),

  // --- Document Upload / Pipeline ---
  uploadDoc: async (file) => {
    const form = new FormData();
    form.append("file", file);

    const res = await api.post("/chat/docs/upload", form, {
      headers: { "Content-Type": "multipart/form-data" },
    });

    const raw = res.data || {};

    // normalize backend shape → consistent frontend naming
    const sessionId =
      raw.sessionId || raw.session_id || raw.id || raw._id || null;
    const title = raw.title || file.name || "Untitled Document";
    const overview = raw.overview || null;
    const status = raw.status || "processing";

    return { sessionId, title, overview, status };
  },

  // --- Status + Overview Polling ---
  getStatus: (sessionId) =>
    api.get(`/chat/sessions/${sessionId}/status`).then((r) => r.data),

  getOverview: async (sessionId) => {
    // Backend returns a JSON object (with keys: overview, topics, representatives...)
    const res = await api.get(`/chat/sessions/${sessionId}/overview`);
    return res.data; // return the WHOLE object as-is
  },

  startSummarizer: (sessionId, opts = {}) =>
    api
      .post(
        `/chat/sessions/${sessionId}/summarize`,
        {},
        {
          params: {
            demo: opts.demo ?? undefined,
            demo_json: opts.demoJson ?? undefined,
          },
        }
      )
      .then((r) => r.data),

  getSummary: (sessionId) =>
    api.get(`/chat/sessions/${sessionId}/summary`).then((r) => r.data),

  // --- QA (mirrors Summary pattern) ---
  startQA: (sessionId, { question }) =>
    api
      .post(`/chat/sessions/${sessionId}/qa`, { question })
      .then((r) => r.data), // may include .qa immediately if POST is sync

  getQA: async (sessionId) => {
    try {
      const res = await api.get(`/chat/sessions/${sessionId}/qa`);
      const data = res?.data;
      if (!data) return null;
      // Support both { ok, qa } and direct QA object with final_markdown
      if (data.qa) return data.qa;
      return data.final_markdown ? data : null;
    } catch (err) {
      // Treat 404 as "not ready yet"
      if (err?.response?.status === 404) return null;
      throw err;
    }
  },

  pollQAResult: async (
    sessionId,
    { intervalMs = 1200, timeoutMs = 120000 } = {}
  ) => {
    const t0 = Date.now();
    // eslint-disable-next-line no-constant-condition
    while (true) {
      const qa = await ChatAPI.getQA(sessionId);
      if (qa?.final_markdown) return qa;
      if (Date.now() - t0 > timeoutMs)
        throw new Error("QA polling timed out");
      await new Promise((r) => setTimeout(r, intervalMs));
    }
  },
// --- Session Audio (one per session) ---
startAudio: async (sessionId) => {
  const { data } = await api.post(`/chat/sessions/${sessionId}/audio/start`, {});
  return { started: !!data?.started, audio_id: data?.audio_id || null };
},

getAudioStatus: async (sessionId) => {
  try {
    const { data } = await api.get(`/chat/sessions/${sessionId}/audio/status`);

    // 1) normalize backend status
    const raw = (data?.status || "idle").toLowerCase();
    const status = raw === "done" ? "ready" : raw;

    // 2) ensure audio_url is absolute (backend returns /media/...)
    const makeAbs = (u) => {
      if (!u) return null;
      if (/^https?:\/\//i.test(u)) return u; // already absolute
      // use VITE_BACKEND_URL if set; strip trailing /api
      const base = (import.meta.env.VITE_BACKEND_URL || "").replace(/\/api\/?$/i, "");
      const origin = base || window.location.origin;
      return `${origin}${u.startsWith("/") ? u : `/${u}`}`;
    };

    return {
      status,
      progress: typeof data?.progress === "number" ? data.progress : null,
      url: makeAbs(data?.audio_url || null),
      error: data?.error_msg || null,
      meta: data?.meta || {},
      audio_id: data?._id || data?.audio_id || null,
    };
  } catch (err) {
    if (err?.response?.status === 404) {
      return { status: "idle", progress: null, url: null, error: null, meta: {}, audio_id: null };
    }
    throw err;
  }
},

  
};

// --- TTS ---
export const TTS = {
  generate: ({ messageId, text, voice }) =>
    api.post("/tts/generate", { messageId, text, voice }).then((r) => r.data),
};
