// src/App.jsx
import React from "react";
import { Routes, Route, Link, Navigate } from "react-router-dom";
import Signup from "./pages/Signup";
import Login from "./pages/Login";
import Home from "./pages/Home";
import Chatbot from "./pages/Chatbot";
import ProtectedRoute from "./components/ProtectedRoute";

export default function App() {
  return (
    <div style={{ padding: 20 }}>
      <Routes>
       <Route path="/" element={<Home />} />

        {/* Public routes */}
        <Route path="/signup" element={<Signup />} />
        <Route path="/login" element={<Login />} />

        {/* Protected chat routes */}
        <Route
          path="/chat"
          element={
            <ProtectedRoute>
              <Chatbot />
            </ProtectedRoute>
          }
        />
        {/* 👇 This one handles navigation after upload */}
        <Route
          path="/chat/:sessionId"
          element={
            <ProtectedRoute>
              <Chatbot />
            </ProtectedRoute>
          }
        />

        {/* Fallback */}
        <Route path="*" element={<div className="p-6">404</div>} />
      </Routes>
    </div>
  );
}
