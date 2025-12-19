"use client";

import React, { useState, useContext } from "react";
import { useNavigate, Link } from "react-router-dom";
import { Mail, Lock, ChevronLeft, Brain } from "lucide-react";
import { AuthContext } from "../AuthContext";

export default function Login() {
  const { login } = useContext(AuthContext);
  const navigate = useNavigate();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [msg, setMsg] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [showPassword, setShowPassword] = useState(false);

  const onSubmit = async (e) => {
    e.preventDefault();
    setMsg("");
    if (!email || !password) {
      setMsg("Please fill in all fields");
      return;
    }
    setIsLoading(true);
    try {
      const res = await login(email, password);
      setIsLoading(false);
      if (res?.ok) navigate("/chat");
      else setMsg(res?.error || "Login failed");
    } catch (err) {
      setIsLoading(false);
      setMsg(err?.message || "Login failed");
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-sage-50 via-white to-teal-50 flex items-center justify-center p-6">
      {/* Top nav */}
      <nav className="fixed top-4 left-1/2 -translate-x-1/2 z-40 w-full max-w-7xl px-6">
        <div className="flex items-center justify-between bg-white/40 backdrop-blur-md rounded-full px-4 py-2 border border-[var(--border)]">
          <div className="flex items-center gap-3">
            <div
              onClick={() => navigate("/")}
              className="w-9 h-9 rounded-lg bg-gradient-to-br from-sage-600 to-teal-600 flex items-center justify-center cursor-pointer"
              title="Sage"
            >
              <Brain className="w-4 h-4 text-white" />
            </div>
            <span className="font-semibold text-black">Sage</span>
          </div>

          <div className="flex items-center gap-4">
            <Link to="/" className="text-sm text-black hover:text-sage-900">
              Home
            </Link>
            <Link
              to="/signup"
              className="px-4 py-1 rounded-full bg-sage-900 text-white text-sm hover:bg-sage-800"
            >
              Sign Up
            </Link>
          </div>
        </div>
      </nav>

      {/* Login card */}
      <div className="relative w-full max-w-md mt-8">
        <div className="text-center mb-6 mt-6">
          <div className="inline-flex items-center justify-center w-12 h-12 bg-gradient-to-br from-sage-600 to-teal-600 rounded-lg mb-3">
            <ChevronLeft className="text-white" size={20} />
          </div>
          <h1 className="text-3xl font-bold text-black mb-1">Welcome Back</h1>
          <p className="text-sm text-black">Sign in to your account to continue</p>
        </div>

        <div className="bg-[var(--panel)]/90 rounded-2xl shadow-xl p-8 border border-[var(--border)]">
          <form onSubmit={onSubmit} className="space-y-4">
            {/* Email */}
            <div>
              <label className="block text-sm font-medium text-black mb-1">
                Email Address
              </label>
              <div className="relative">
                <Mail className="absolute left-3 top-1/2 -translate-y-1/2 text-black/70" size={18} />
                <input
                  type="email"
                  placeholder="you@example.com"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="w-full pl-10 pr-4 py-2.5 border border-[var(--border)] rounded-lg bg-[var(--input)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)] transition placeholder:text-black text-black"
                />
              </div>
            </div>

            {/* Password */}
            <div>
              <label className="block text-sm font-medium text-black mb-1">
                Password
              </label>
              <div className="relative">
                <Lock className="absolute left-3 top-1/2 -translate-y-1/2 text-black/70" size={18} />
                <input
                  type={showPassword ? "text" : "password"}
                  placeholder="••••••••"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="w-full pl-10 pr-10 py-2.5 border border-[var(--border)] rounded-lg bg-[var(--input)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)] transition placeholder:text-black text-black"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword(!showPassword)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-black/70 hover:text-black transition"
                >
                  {showPassword ? "Hide" : "Show"}
                </button>
              </div>
            </div>

            {/* Error Message */}
            {msg && (
              <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-sm text-red-700">
                {msg}
              </div>
            )}

            <div className="space-y-3">
              <button
                type="submit"
                disabled={isLoading}
                className="w-full rounded-xl py-2.5 font-semibold text-white bg-gradient-to-r from-sage-600 to-teal-600 hover:brightness-105 transition disabled:opacity-60"
              >
                {isLoading ? "Signing in..." : "Sign In"}
              </button>

              <div className="text-center text-sm text-black">
                Don’t have an account?{" "}
                <Link to="/signup" className="text-sage-700 font-semibold hover:underline">
                  Sign up
                </Link>
              </div>
            </div>
          </form>
        </div>

        <div className="mt-4 text-center text-xs text-black">
          By signing in, you agree to Sage’s{" "}
          <Link to="/terms" className="underline hover:text-sage-700">
            Terms
          </Link>
          .
        </div>
      </div>
    </div>
  );
}
