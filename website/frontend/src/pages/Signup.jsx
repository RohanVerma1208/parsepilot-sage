"use client";

import React from "react";
import { Link, useNavigate } from "react-router-dom";
import { ChevronRight, Brain } from "lucide-react";
import SignupForm from "../components/SignupForm";

export default function Signup() {
  const navigate = useNavigate();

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
              to="/login"
              className="px-4 py-1 rounded-full bg-sage-900 text-white text-sm hover:bg-sage-800"
            >
              Log In
            </Link>
          </div>
        </div>
      </nav>

      {/* Signup Card */}
      <div className="relative w-full max-w-md mt-8">
        <div className="text-center mb-6 mt-6">
          <div className="inline-flex items-center justify-center w-12 h-12 bg-gradient-to-br from-sage-600 to-teal-600 rounded-lg mb-3">
            <ChevronRight className="text-white" size={20} />
          </div>
          <h1 className="text-3xl font-bold text-black mb-1">
            Create your account
          </h1>
          <p className="text-sm text-black">Join Sage to start smarter research</p>
        </div>

        <div className="bg-[var(--panel)]/90 rounded-2xl shadow-xl p-8 border border-[var(--border)]">
          <SignupForm />

          <div className="mt-6 text-center text-sm text-black">
            Already have an account?{" "}
            <Link to="/login" className="text-sage-700 font-semibold hover:underline">
              Sign in
            </Link>
          </div>
        </div>

        <div className="mt-4 text-center text-xs text-black">
          By creating an account, you agree to our{" "}
          <Link to="/privacy" className="underline hover:text-sage-700">
            Privacy Policy
          </Link>
          .
        </div>
      </div>
    </div>
  );
}
