// src/components/SignupForm.jsx
import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import axios from "axios";
import { Mail, User, Lock, AlertCircle, CheckCircle2 } from "lucide-react";

export default function SignupForm() {
  const navigate = useNavigate();

  const [email, setEmail] = useState("");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [message, setMessage] = useState("");
  const [isError, setIsError] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [showPassword, setShowPassword] = useState(false);

  // API base url: set VITE_API_URL in .env, else fallback
  const BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

  const validateForm = () => {
    if (!email || !username || !password) {
      setMessage("Please fill in all fields");
      setIsError(true);
      return false;
    }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
      setMessage("Please enter a valid email");
      setIsError(true);
      return false;
    }
    if (username.length < 3) {
      setMessage("Username must be at least 3 characters");
      setIsError(true);
      return false;
    }
    if (password.length < 6) {
      setMessage("Password must be at least 6 characters");
      setIsError(true);
      return false;
    }
    return true;
  };

  const onSubmit = async (e) => {
    e.preventDefault();
    setMessage("");
    setIsError(false);

    if (!validateForm()) return;

    setIsLoading(true);
    try {
      // send to backend signup endpoint
      const resp = await axios.post(
        `${BASE_URL}/api/auth/signup`,
        { email, username, password },
        {
          headers: { "Content-Type": "application/json" },
          // withCredentials: true // enable if your backend sets cookies
        }
      );

      // Expect backend to return 201 or 200 on success
      if (resp.status === 201 || resp.status === 200) {
        setMessage("✨ Account created successfully! Redirecting to login...");
        setIsError(false);

        // short delay so user sees success message, then navigate to login
        setTimeout(() => {
          navigate("/login");
        }, 1200);
      } else {
        // If backend returns 200 but with an error payload
        const msg = resp.data?.detail || "Signup failed";
        setMessage(msg);
        setIsError(true);
      }
    } catch (err) {
      // best-effort pull message from backend
      const msg =
        err?.response?.data?.detail ||
        err?.response?.data?.message ||
        err?.message ||
        "Something went wrong. Please try again.";
      setMessage(msg);
      setIsError(true);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <form onSubmit={onSubmit} className="space-y-4">
      {/* Email Field */}
      <div>
        <label className="block text-sm font-medium text-foreground mb-1.5">Email Address</label>
        <div className="relative">
          <Mail className="absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" size={18} />
          <input
            type="email"
            placeholder="you@example.com"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="w-full pl-10 pr-4 py-2.5 border border-border rounded-lg bg-background focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent transition"
            disabled={isLoading}
          />
        </div>
      </div>

      {/* Username Field */}
      <div>
        <label className="block text-sm font-medium text-foreground mb-1.5">Username</label>
        <div className="relative">
          <User className="absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" size={18} />
          <input
            type="text"
            placeholder="your_username"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            className="w-full pl-10 pr-4 py-2.5 border border-border rounded-lg bg-background focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent transition"
            disabled={isLoading}
          />
        </div>
      </div>

      {/* Password Field */}
      <div>
        <label className="block text-sm font-medium text-foreground mb-1.5">Password</label>
        <div className="relative">
          <Lock className="absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" size={18} />
          <input
            type={showPassword ? "text" : "password"}
            placeholder="••••••••"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="w-full pl-10 pr-10 py-2.5 border border-border rounded-lg bg-background focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent transition"
            disabled={isLoading}
          />
          <button
            type="button"
            onClick={() => setShowPassword(!showPassword)}
            className="absolute right-3 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground transition"
            aria-label="Toggle password visibility"
            disabled={isLoading}
          >
            {showPassword ? "👁️" : "👁️‍🗨️"}
          </button>
        </div>
      </div>

      {/* Message Alert */}
      {message && (
        <div
          className={`flex items-start gap-3 p-3 rounded-lg ${
            isError ? "bg-error/10 border border-error/30" : "bg-green-50 border border-green-200"
          }`}
        >
          {isError ? (
            <AlertCircle className="text-error mt-0.5" size={18} />
          ) : (
            <CheckCircle2 className="text-green-600 mt-0.5" size={18} />
          )}
          <p className={`text-sm font-medium ${isError ? "text-error" : "text-green-700"}`}>{message}</p>
        </div>
      )}

      {/* Submit Button */}
      <button
        type="submit"
        disabled={isLoading}
        className="w-full rounded-xl py-2.5 font-semibold text-white bg-gradient-to-r from-sage-600 to-teal-600 hover:brightness-105 transition disabled:opacity-60 mt-6"

      >
        {isLoading ? "Creating Account..." : "Sign Up"}
      </button>

      {/* Terms */}
      <p className="text-xs text-muted-foreground text-center">
        By signing up, you agree to our{" "}
        <a href="#" className="text-primary hover:underline">
          Terms of Service
        </a>{" "}
        and{" "}
        <a href="#" className="text-primary hover:underline">
          Privacy Policy
        </a>
      </p>
    </form>
  );
}
