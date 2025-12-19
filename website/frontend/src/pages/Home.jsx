// src/pages/Home.jsx
"use client";

import { motion } from "framer-motion";
import {
  ArrowRight,
  Upload,
  Brain,
  MessageCircle,
  Lock,
  Zap,
  BookOpen,
  Star,
  CheckCircle,
  Users,
  CloudLightning as Lightning,
} from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";

export default function Home() {
  const [email, setEmail] = useState("");
  const [subscribed, setSubscribed] = useState(false);

  const fadeInUp = {
    initial: { opacity: 0, y: 20 },
    whileInView: { opacity: 1, y: 0 },
    transition: { duration: 0.6 },
    viewport: { once: true },
  };

  const fadeIn = {
    initial: { opacity: 0 },
    whileInView: { opacity: 1 },
    transition: { duration: 0.8 },
    viewport: { once: true },
  };

  const handleSubscribe = (e) => {
    e.preventDefault();
    setSubscribed(true);
    setEmail("");
    setTimeout(() => setSubscribed(false), 3000);
  };

  const testimonials = [
    {
      name: "Dr. Sarah Chen",
      role: "Research Scientist",
      content: "Sage reduced my paper review time by 70%. The cited answers are incredibly accurate.",
      avatar: "👩‍🔬",
    },
    {
      name: "Marcus Johnson",
      role: "PhD Student",
      content: "Finally a tool that understands complex academic papers. Game-changer for my thesis work.",
      avatar: "👨‍🎓",
    },
    {
      name: "Elena Rodriguez",
      role: "Data Analyst",
      content: "The inline citations are perfect for my reports. Clients love the transparency.",
      avatar: "👩‍💼",
    },
  ];

  return (
    <div className="min-h-screen bg-gradient-to-br from-sage-50 via-white to-teal-50 overflow-hidden">
      {/* Navigation */}
      <nav className="fixed top-0 w-full z-50 bg-white/80 backdrop-blur-md border-b border-sage-100">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-sage-600 to-teal-600 flex items-center justify-center">
              <Brain className="w-5 h-5 text-white" />
            </div>
            <span className="font-semibold text-lg text-sage-900">Sage</span>
          </div>

          <div className="flex items-center gap-6">
            <a href="#features" className="text-sage-600 hover:text-sage-900 transition-colors font-medium">
              Features
            </a>

            <Link to="/login" className="text-sage-600 hover:text-sage-900 transition-colors font-medium">
              Login
            </Link>

            <Link
              to="/signup"
              className="px-6 py-2 rounded-full bg-sage-900 text-white font-medium hover:bg-sage-800 transition-colors"
            >
              Sign Up
            </Link>
          </div>
        </div>
      </nav>

      {/* Hero Section */}
      <section className="pt-32 pb-20 px-6 relative min-h-screen flex items-center">
        <div className="max-w-4xl mx-auto text-center w-full">
          <motion.h1
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.8, ease: "easeOut" }}
            className="text-6xl md:text-7xl lg:text-8xl font-bold bg-gradient-to-r from-sage-900 via-teal-700 to-sage-900 bg-clip-text text-transparent mb-6 leading-tight text-balance"
          >
            Meet Sage
          </motion.h1>

          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.6, delay: 0.1 }}
            className="text-2xl md:text-3xl text-sage-700 font-semibold mb-8"
          >
            Your AI Research Companion
          </motion.div>

          <motion.p
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.8, delay: 0.2 }}
            className="text-lg md:text-xl text-sage-600 mb-12 leading-relaxed max-w-2xl mx-auto text-pretty"
          >
            Upload papers, ask questions, and get answers with inline citations. Transform how you research with
            AI-powered precision.
          </motion.p>

          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.8, delay: 0.3 }}
            className="flex flex-col sm:flex-row gap-4 justify-center items-center mb-16"
          >
            <motion.button
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
              className="px-8 py-4 rounded-full bg-gradient-to-r from-sage-600 to-teal-600 text-white font-semibold hover:shadow-lg hover:shadow-sage-600/40 transition-all flex items-center gap-2"
            >
              Try Sage Now
              <ArrowRight className="w-4 h-4" />
            </motion.button>
           
          </motion.div>

          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.8, delay: 0.4 }}
            className="grid grid-cols-3 gap-8 max-w-3xl mx-auto text-center"
          >
            {[
              { value: "10K+", label: "Active Researchers" },
              { value: "2M+", label: "Papers Analyzed", gradient: true },
              { value: "98%", label: "Citation Accuracy" },
            ].map((stat, i) => (
              <motion.div key={i} whileHover={{ y: -5 }} className="p-6 rounded-xl bg-white/60 backdrop-blur-sm border border-sage-100/50 hover:border-teal-300/50 transition-all">
                <p className={`text-3xl md:text-4xl font-bold mb-2 ${stat.gradient ? "text-teal-600" : "text-sage-900"}`}>
                  {stat.value}
                </p>
                <p className="text-sm md:text-base text-sage-600">{stat.label}</p>
              </motion.div>
            ))}
          </motion.div>

          {/* Animated Background Blobs */}
          <motion.div
            animate={{ y: [0, 30, 0], x: [0, 10, 0] }}
            transition={{ duration: 5, repeat: Number.POSITIVE_INFINITY }}
            className="absolute top-40 right-10 w-72 h-72 bg-gradient-to-br from-teal-200/30 to-sage-200/30 rounded-full blur-3xl pointer-events-none"
          />
          <motion.div
            animate={{ y: [0, -30, 0], x: [0, -10, 0] }}
            transition={{ duration: 6, repeat: Number.POSITIVE_INFINITY }}
            className="absolute top-64 left-5 w-80 h-80 bg-gradient-to-br from-sage-200/30 to-teal-200/30 rounded-full blur-3xl pointer-events-none"
          />
        </div>
      </section>

      {/* How It Works */}
      <section className="py-24 px-6 bg-white/40">
        <div className="max-w-7xl mx-auto">
          <motion.div {...fadeInUp} className="text-center mb-16">
            <h2 className="text-3xl md:text-4xl font-bold text-sage-900 mb-4">How It Works</h2>
            <p className="text-lg text-sage-600">Three simple steps to unlock your research potential</p>
          </motion.div>

          <div className="grid md:grid-cols-3 gap-12">
            {[
              {
                icon: Upload,
                title: "Upload Your Document",
                description:
                  "Share PDFs, research papers, reports, or notes in seconds. Sage reads and understands everything.",
              },
              {
                icon: Brain,
                title: "Sage Analyzes & Summarizes",
                description:
                  "Our AI extracts key insights, identifies patterns, and creates comprehensive summaries instantly.",
              },
              {
                icon: MessageCircle,
                title: "Ask & Explore with Citations",
                description:
                  "Ask natural questions and receive answers grounded in your documents with precise inline citations.",
              },
            ].map((step, i) => (
              <motion.div key={i} {...fadeInUp} className="p-8 rounded-2xl bg-gradient-to-br from-white to-sage-50 border border-sage-100 hover:border-teal-300 hover:shadow-lg transition-all">
                <div className="w-14 h-14 rounded-xl bg-gradient-to-br from-sage-100 to-teal-100 flex items-center justify-center mb-6">
                  <step.icon className="w-7 h-7 text-sage-700" />
                </div>
                <h3 className="text-xl font-semibold text-sage-900 mb-3">{step.title}</h3>
                <p className="text-sage-600 leading-relaxed">{step.description}</p>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* Features Grid */}
      <section id="features" className="py-24 px-6 scroll-mt-20">
        <div className="max-w-7xl mx-auto">
          <motion.div {...fadeInUp} className="text-center mb-16">
            <h2 className="text-3xl md:text-4xl font-bold text-sage-900 mb-4">Powerful Features</h2>
            <p className="text-lg text-sage-600">Everything you need for advanced research</p>
          </motion.div>

          <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
            {[
              {
                icon: BookOpen,
                title: "Document Understanding",
                description: "Advanced NLP technology that deeply comprehends complex documents and technical papers.",
              },
              {
                icon: MessageCircle,
                title: "Inline Cited Answers",
                description:
                  "Every answer links directly to source material with precise citations and page references.",
              },
              {
                icon: Lightning,
                title: "Smart Research Summaries",
                description: "Auto-generated summaries that capture the essence and key findings of your documents.",
              },
              {
                icon: Brain,
                title: "AI-Powered Insights",
                description: "Discover patterns and relationships you might have missed in your research.",
              },
              {
                icon: Lock,
                title: "Secure Private Sessions",
                description: "Your documents stay private. No data sharing or training on your content.",
              },
              {
                icon: Zap,
                title: "Seamless Integration",
                description: "Works with your existing workflow. No complex setup required to get started.",
              },
            ].map((feature, i) => (
              <motion.div key={i} {...fadeInUp} className="p-6 rounded-xl bg-gradient-to-br from-sage-50 to-white border border-sage-100 hover:border-teal-300 hover:bg-gradient-to-br hover:from-teal-50 hover:to-white transition-all">
                <div className="w-12 h-12 rounded-lg bg-gradient-to-br from-sage-200 to-teal-200 flex items-center justify-center mb-4">
                  <feature.icon className="w-6 h-6 text-sage-700" />
                </div>
                <h3 className="text-lg font-semibold text-sage-900 mb-2">{feature.title}</h3>
                <p className="text-sm text-sage-600">{feature.description}</p>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* Showcase Section */}
      <section className="py-24 px-6 bg-white/40">
        <div className="max-w-6xl mx-auto">
          <motion.div {...fadeInUp} className="text-center mb-16">
            <h2 className="text-3xl md:text-4xl font-bold text-sage-900 mb-4">See Sage in Action</h2>
            <p className="text-lg text-sage-600">Experience the power of intelligent document analysis</p>
          </motion.div>

          <motion.div {...fadeIn} className="rounded-2xl overflow-hidden border border-sage-200 bg-gradient-to-br from-white to-sage-50 shadow-xl">
            <div className="p-8">
              {/* Mock Chat Interface */}
              <div className="space-y-6">
                <div className="flex justify-end">
                  <div className="max-w-md bg-gradient-to-r from-sage-600 to-teal-600 text-white rounded-2xl rounded-tr-lg p-4">
                    <p className="font-medium">What are the main findings of this study?</p>
                  </div>
                </div>

                <div className="flex justify-start">
                  <div className="max-w-2xl bg-sage-50 border border-sage-200 rounded-2xl rounded-tl-lg p-4">
                    <div className="flex items-start gap-3 mb-3">
                      <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-sage-600 to-teal-600 flex items-center justify-center flex-shrink-0">
                        <Brain className="w-4 h-4 text-white" />
                      </div>
                      <div className="flex-1">
                        <p className="text-sm font-semibold text-sage-900">Sage</p>
                        <p className="text-sage-700 leading-relaxed mt-1">
                          The study identifies three primary findings: First,{" "}
                          <span className="bg-teal-100 px-1 rounded">the adoption rate increased by 47% (p. 12)</span>. Second,{" "}
                          <span className="bg-teal-100 px-1 rounded">implementation costs were 23% lower than expected (p. 28)</span>.
                        </p>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="flex justify-end">
                  <div className="max-w-md bg-gradient-to-r from-sage-600 to-teal-600 text-white rounded-2xl rounded-tr-lg p-4">
                    <p className="font-medium">How does this compare to previous implementations?</p>
                  </div>
                </div>

                <div className="flex justify-start">
                  <div className="max-w-2xl bg-sage-50 border border-sage-200 rounded-2xl rounded-tl-lg p-4">
                    <div className="flex items-start gap-3">
                      <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-sage-600 to-teal-600 flex items-center justify-center flex-shrink-0">
                        <Brain className="w-4 h-4 text-white" />
                      </div>
                      <div className="flex-1">
                        <p className="text-sm font-semibold text-sage-900">Sage</p>
                        <p className="text-sage-700 leading-relaxed mt-1">
                          Compared to the 2021 deployment discussed in Chapter 3, this implementation shows{" "}
                          <span className="bg-teal-100 px-1 rounded">2.3x faster processing (p. 31)</span> and{" "}
                          <span className="bg-teal-100 px-1 rounded">34% cost reduction (p. 35)</span>.
                        </p>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </motion.div>
        </div>
      </section>

      {/* Testimonials */}
      <section className="py-24 px-6">
        <div className="max-w-7xl mx-auto">
          <motion.div {...fadeInUp} className="text-center mb-16">
            <h2 className="text-3xl md:text-4xl font-bold text-sage-900 mb-4">Loved by Researchers</h2>
            <p className="text-lg text-sage-600">Join thousands trusting Sage with their research</p>
          </motion.div>

          <div className="grid md:grid-cols-3 gap-8">
            {testimonials.map((testimonial, i) => (
              <motion.div key={i} {...fadeInUp} className="p-8 rounded-2xl bg-gradient-to-br from-white to-sage-50 border border-sage-100 hover:border-teal-300 transition-all">
                <div className="flex items-center gap-1 mb-4">
                  {[...Array(5)].map((_, j) => (
                    <Star key={j} className="w-4 h-4 fill-teal-500 text-teal-500" />
                  ))}
                </div>
                <p className="text-sage-700 leading-relaxed mb-6">"{testimonial.content}"</p>
                <div className="flex items-center gap-3">
                  <div className="text-2xl">{testimonial.avatar}</div>
                  <div>
                    <p className="font-semibold text-sage-900">{testimonial.name}</p>
                    <p className="text-sm text-sage-600">{testimonial.role}</p>
                  </div>
                </div>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* Newsletter CTA */}
      <section className="py-24 px-6 bg-gradient-to-r from-sage-600 via-teal-500 to-sage-600 relative overflow-hidden">
        <motion.div
          animate={{ rotate: 360 }}
          transition={{ duration: 20, repeat: Number.POSITIVE_INFINITY, ease: "linear" }}
          className="absolute top-0 right-0 w-96 h-96 bg-white/10 rounded-full blur-3xl pointer-events-none"
        />
        <motion.div
          animate={{ rotate: -360 }}
          transition={{ duration: 25, repeat: Number.POSITIVE_INFINITY, ease: "linear" }}
          className="absolute bottom-0 left-0 w-96 h-96 bg-white/10 rounded-full blur-3xl pointer-events-none"
        />

        <div className="max-w-2xl mx-auto text-center relative z-10">
          <motion.h2 {...fadeInUp} className="text-3xl md:text-4xl font-bold text-white mb-6">
            Stay Updated with Sage
          </motion.h2>
          <motion.p {...fadeInUp} className="text-xl text-white/90 mb-8">
            Get research tips, product updates, and exclusive insights delivered to your inbox.
          </motion.p>
          <motion.form {...fadeInUp} onSubmit={handleSubscribe} className="flex flex-col sm:flex-row gap-3">
            <input
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="Enter your email"
              required
              className="flex-1 px-6 py-3 rounded-full bg-white/20 text-white placeholder-white/60 border border-white/30 focus:outline-none focus:border-white focus:bg-white/30 transition-all"
            />
            <button
              type="submit"
              className="px-8 py-3 rounded-full bg-white text-sage-600 font-semibold hover:bg-sage-50 transition-colors"
            >
              {subscribed ? "✓ Subscribed!" : "Subscribe"}
            </button>
          </motion.form>
          {subscribed && <p className="text-white/80 text-sm mt-4">Thanks for subscribing! Check your email for confirmation.</p>}
        </div>
      </section>

      {/* Footer */}
      <footer className="bg-sage-900 text-white py-12 px-6">
        <div className="max-w-7xl mx-auto">
          <div className="grid md:grid-cols-4 gap-8 mb-12">
            <div>
              <div className="flex items-center gap-2 mb-4">
                <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-teal-400 to-sage-400 flex items-center justify-center">
                  <Brain className="w-5 h-5 text-sage-900" />
                </div>
                <span className="font-semibold text-lg">Sage</span>
              </div>
              <p className="text-sage-300 text-sm">Wisdom that answers.</p>
            </div>

            <div>
              <h4 className="font-semibold mb-4 text-white">Product</h4>
              <ul className="space-y-2 text-sage-300 text-sm">
                <li>
                  <a href="#features" className="hover:text-white transition-colors">
                    Features
                  </a>
                </li>
                <li>
                  <a href="#" className="hover:text-white transition-colors">
                    Security
                  </a>
                </li>
              </ul>
            </div>

            <div>
              <h4 className="font-semibold mb-4 text-white">Resources</h4>
              <ul className="space-y-2 text-sage-300 text-sm">
                <li>
                  <a href="#" className="hover:text-white transition-colors">
                    Documentation
                  </a>
                </li>
                <li>
                  <a href="#" className="hover:text-white transition-colors">
                    Guides
                  </a>
                </li>
                <li>
                  <a href="#" className="hover:text-white transition-colors">
                    Blog
                  </a>
                </li>
              </ul>
            </div>

            <div>
              <h4 className="font-semibold mb-4 text-white">Company</h4>
              <ul className="space-y-2 text-sage-300 text-sm">
                <li>
                  <a href="#" className="hover:text-white transition-colors">
                    About
                  </a>
                </li>
                <li>
                  <a href="#" className="hover:text-white transition-colors">
                    Twitter
                  </a>
                </li>
                <li>
                  <a href="#" className="hover:text-white transition-colors">
                    LinkedIn
                  </a>
                </li>
              </ul>
            </div>
          </div>

          <div className="border-t border-sage-800 pt-8 flex flex-col md:flex-row justify-between items-center text-sage-400 text-sm gap-6">
            <p>&copy; {new Date().getFullYear()} Sage. All rights reserved.</p>
            <div className="flex gap-6">
              <a href="#" className="hover:text-white transition-colors">
                Privacy Policy
              </a>
              <a href="#" className="hover:text-white transition-colors">
                Terms of Service
              </a>
              <a href="#" className="hover:text-white transition-colors">
                Contact
              </a>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}
