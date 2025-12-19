// src/lib/useSessionPoll.js
import { useEffect, useRef, useState } from "react";
import { ChatAPI } from "./chatApi";

/**
 * Polls a session until overview is ready, then calls onOverview(overview).
 * Options:
 *  - intervalMs: polling interval
 *  - maxMs: hard timeout
 *  - onOverview(overview): callback when overview is ready
 *  - onError(errorMessage): callback on error/timeout
 */
export function useSessionPoll(sessionId, {
  intervalMs = 1500,
  maxMs = 60000,
  onOverview,
  onError,
} = {}) {
  const [status, setStatus] = useState(null);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState(null);
  const [overview, setOverview] = useState(null);
  const timerRef = useRef(null);
  const startedAtRef = useRef(0);

  useEffect(() => {
    if (!sessionId) return;

    let cancelled = false;
    startedAtRef.current = Date.now();

    const clear = () => {
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };

    const normalize = (s) => {
      // tolerate "done" | "ready" | "completed"
      if (!s) return "processing";
      const v = (s + "").toLowerCase();
      if (["done", "ready", "completed"].includes(v)) return "done";
      if (["error", "failed"].includes(v)) return "error";
      return "processing";
    };

    const tick = async () => {
      try {
        const s = await ChatAPI.getStatus(sessionId); // { status, progress? }
        if (cancelled) return;

        const norm = normalize(s?.status);
        setStatus(norm);
        setProgress(s?.progress ?? 0);

        if (norm === "done") {
          // Try to fetch overview; treat 202 as "not yet"
          try {
            const ov = await ChatAPI.getOverview(sessionId);
            if (!cancelled && ov) {
              setOverview(ov);
              clear();
              onOverview && onOverview(ov);
            }
          } catch (err) {
            // If 202, keep polling; else stop and surface error
            const code = err?.response?.status;
            if (code !== 202) {
              const msg = err?.response?.data?.detail || err.message || "Failed to fetch overview";
              if (!cancelled) {
                setError(msg);
                clear();
                onError && onError(msg);
              }
            }
          }
        } else if (norm === "error") {
          const msg = s?.error_msg || "Pipeline failed";
          if (!cancelled) {
            setError(msg);
            clear();
            onError && onError(msg);
          }
        } else {
          // still processing; check timeout
          if (Date.now() - startedAtRef.current > maxMs) {
            const msg = "Timed out while preparing the overview.";
            if (!cancelled) {
              setError(msg);
              clear();
              onError && onError(msg);
            }
          }
        }
      } catch (e) {
        // transient network errors: stop or keep? Safer to stop + surface error
        const msg = e?.response?.data?.detail || e.message || "Status check failed";
        if (!cancelled) {
          setError(msg);
          clear();
          onError && onError(msg);
        }
      }
    };

    // kick once, then poll
    tick();
    timerRef.current = setInterval(tick, intervalMs);

    return () => {
      cancelled = true;
      clear();
    };
  }, [sessionId, intervalMs, maxMs, onOverview, onError]);

  return { status, progress, error, overview };
}
