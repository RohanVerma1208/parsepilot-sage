// src/pages/Chatbot.jsx
import { useEffect, useState } from "react";
import { useParams, useNavigate } from "react-router-dom";
import { AnimatePresence, motion } from "framer-motion";
import { useChat } from "../context/ChatContext";
import Sidebar from "../components/Sidebar";
import ChatHeader from "../components/ChatHeader";
import MessageList from "../components/MessageList";
import Composer from "../components/Composer";
import AudioPanel from "../components/AudioPanel";

export default function Chatbot() {
  const { sessionId } = useParams(); // /chat/:sessionId
  const navigate = useNavigate();

  const {
    currentSessionId,
    selectSession,
    messages,
    startOverviewPolling,

    // NEW for summarize flow
    hasOverview,
    hasSummary,
    runSummarizer,
    summarizingFor,
    ensureOverviewOnLoad,

    // NEW: session-audio hydration
    ensureAudioOnLoad,
  } = useChat();

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [audioPanelOpen, setAudioPanelOpen] = useState(true);
  const [isMobile, setIsMobile] = useState(false);
  const [isTablet, setIsTablet] = useState(false);

  // Keep context in sync when URL param changes
  useEffect(() => {
    if (sessionId) {
      selectSession(sessionId);
      // make sure overview & audio reappear after refresh
    }
  }, [sessionId, selectSession, ensureOverviewOnLoad, ensureAudioOnLoad]);

  // If user lands on /chat (no :sessionId) but we know a currentSessionId, push to it
  useEffect(() => {
    if (!sessionId && currentSessionId) {
      navigate(`/chat/${currentSessionId}`, { replace: true });
    }
  }, [sessionId, currentSessionId, navigate]);

  // Responsive flags
  useEffect(() => {
    const setFlags = () => {
      const w = window.innerWidth;
      setIsMobile(w < 768); // < md
      setIsTablet(w < 1024); // < lg
    };
    setFlags();
    window.addEventListener("resize", setFlags);
    return () => window.removeEventListener("resize", setFlags);
  }, []);

  // Summarize button state
  const canSummarize =
    !!sessionId &&
    hasOverview(sessionId) &&
    !hasSummary(sessionId) &&
    summarizingFor !== sessionId;

  const isSummarizing = summarizingFor === sessionId;

  return (
    // Page shell: use homepage background gradient and keep full-viewport lock
    <div
      className="fixed inset-0 h-[100dvh] w-[100vw] overflow-hidden 
grid lg:grid-cols-[220px_minmax(0,1fr)_280px] md:grid-cols-[200px_minmax(0,1fr)] grid-cols-1 
bg-gradient-to-br from-sage-50 via-white to-teal-50 text-sage-900"
    >
      {/* Sidebar */}
      <AnimatePresence initial={false}>
        {(sidebarOpen || !isMobile) && (
          <motion.aside
            initial={{ x: isMobile ? -280 : 0 }}
            animate={{ x: 0 }}
            exit={{ x: -280 }}
            transition={{ type: "tween", duration: 0.2 }}
            className={`${
              isMobile ? "absolute z-40" : "relative"
            } h-full min-h-0 overflow-y-auto border-r border-sage-200 
bg-gradient-to-b from-sage-100 via-sage-200/80 to-sage-300/70 backdrop-blur-md`}
          >
            <Sidebar onClose={() => setSidebarOpen(false)} />
          </motion.aside>
        )}
      </AnimatePresence>

      {/* Center column */}
      <main className="flex min-h-0 flex-col">
        {/* Sticky header */}
        <div className="sticky top-0 z-10 border-b border-sage-100 bg-white/80 backdrop-blur-md">
          {/* increased max width so middle column can expand more */}
          <div className="mx-auto w-full max-w-screen-2xl px-4 sm:px-6">
            <ChatHeader
              onToggleSidebar={() => setSidebarOpen((s) => !s)}
              onToggleAudioPanel={() => setAudioPanelOpen((s) => !s)}
              audioPanelOpen={audioPanelOpen}
            />
          </div>
        </div>

        {/* Messages scroller */}
        <div className="flex-1 min-h-0 overflow-y-auto">
          {/* reduced vertical padding (py-3) and increased cap so the message container can grow */}
          <div className="mx-auto w-full max-w-screen-2xl px-4 sm:px-6 py-3">
            {/* The main message area sits on a subtle frosted card to mirror homepage showcase */}
            <div className="rounded-2xl bg-white/60 border border-sage-100 shadow-card-sm p-4 min-h-[40vh] overflow-hidden box-border">
              <MessageList />
            </div>
          </div>
        </div>

        {/* Footer: Summarize button + Composer (compact, inline layout) */}
        <div className="sticky bottom-0 border-t border-sage-100 bg-white/80 backdrop-blur-md supports-[backdrop-filter]:bg-white/80">
          {/* match footer cap with content cap */}
          <div className="mx-auto w-full max-w-screen-2xl px-4 sm:px-6 py-3">
            <div className="flex items-center gap-3">
              {/* Composer area - expands to full width */}
              <div className="flex-1">
                <div className="rounded-full bg-white/90 border border-sage-100 p-2 shadow-sm">
                  <Composer disabled={isSummarizing} />
                </div>
              </div>

              {/* Summarize button on right */}
              <button
                onClick={() => runSummarizer(sessionId)}
                disabled={!canSummarize}
                className={[
                  "flex items-center justify-center gap-2 px-5 py-3 rounded-full font-semibold text-white shadow-sm transition",
                  canSummarize
                    ? "bg-gradient-to-r from-sage-600 to-teal-600 hover:shadow-lg hover:shadow-sage-400/40"
                    : "bg-gray-400 cursor-not-allowed",
                ].join(" ")}
              >
                🧠 Summarize
              </button>
            </div>
          </div>
        </div>
      </main>

      {/* Right panel */}
      <AnimatePresence initial={false}>
        {(!isTablet || audioPanelOpen) && (
          <motion.section
            key="audio-desktop"
            initial={{ x: 360 }}
            animate={{ x: 0 }}
            exit={{ x: 360 }}
            transition={{ type: "tween", duration: 0.2 }}
            className={`${
              isTablet ? "hidden" : "block"
            } h-full min-h-0 overflow-y-auto border-l border-sage-200 
bg-gradient-to-b from-teal-100 via-sage-100/80 to-teal-200/70 backdrop-blur-md`}
          >
            <div className="p-4">
              <AudioPanel />
            </div>
          </motion.section>
        )}
      </AnimatePresence>

      {/* Bottom sheet for tablet/mobile */}
      <AnimatePresence initial={false}>
        {isTablet && audioPanelOpen && (
          <motion.div
            key="audio-sheet"
            initial={{ y: "100%" }}
            animate={{ y: 0 }}
            exit={{ y: "100%" }}
            transition={{ type: "tween", duration: 0.25 }}
            className="fixed bottom-0 left-0 right-0 h-[55dvh] border-t border-sage-100 bg-white/90 z-50 overflow-y-auto rounded-t-2xl shadow-card-md"
          >
            <div className="p-4">
              <AudioPanel />
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
