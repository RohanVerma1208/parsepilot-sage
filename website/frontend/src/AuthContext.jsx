// src/AuthContext.jsx
import React, { createContext, useState, useEffect } from "react";
import api from "./api";  // your axios base (we’ll check this next)

export const AuthContext = createContext();

// ✅ helper to expose token for interceptors
export function getToken() {
  return localStorage.getItem("access_token");
}

export function AuthProvider({ children }) {
  const [user, setUser] = useState(() => {
    const u = localStorage.getItem("user");
    return u ? JSON.parse(u) : null;
  });
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    // optional: verify token on mount
  }, []);

  const login = async (email, password) => {
    setLoading(true);
    try {
      const res = await api.post("/auth/login", { email, password });
      const data = res.data;
      if (data.access_token) {
        localStorage.setItem("access_token", data.access_token);
      }
      if (data.user) {
        localStorage.setItem("user", JSON.stringify(data.user));
        setUser(data.user);
      }
      setLoading(false);
      return { ok: true };
    } catch (err) {
      setLoading(false);
      return { ok: false, error: err?.response?.data?.detail || err.message };
    }
  };

  const signup = async (email, password, username) => {
    setLoading(true);
    try {
      const res = await api.post("/auth/signup", { email, password, username });
      
      // ✅ optional but recommended: auto-login if backend returns token
      if (res.data.access_token) {
        localStorage.setItem("access_token", res.data.access_token);
        localStorage.setItem("user", JSON.stringify(res.data.user));
        setUser(res.data.user);
      }

      setLoading(false);
      return { ok: true, user: res.data };
    } catch (err) {
      setLoading(false);
      return { ok: false, error: err?.response?.data?.detail || err.message };
    }
  };

  const logout = async () => {
    localStorage.removeItem("access_token");
    localStorage.removeItem("user");
    setUser(null);
    try {
      await api.post("/auth/logout"); // optional server cleanup
    } catch (e) { /* ignore */ }
  };

  return (
    <AuthContext.Provider value={{ user, setUser, loading, login, signup, logout }}>
      {children}
    </AuthContext.Provider>
  );
}
