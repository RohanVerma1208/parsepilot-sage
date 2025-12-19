// frontend/tailwind.config.cjs
module.exports = {
  content: [
    "./index.html",
    "./src/**/*.{js,jsx,ts,tsx}"
  ],
  theme: {
    container: {
      center: true,
      padding: {
        DEFAULT: "1.5rem",
        lg: "2rem",
        xl: "4rem",
      },
    },
    extend: {
      colors: {
        /* these keys will create utilities like bg-background, text-foreground */
        background: "#FAFBFC",
        foreground: "#0F1724",
        "muted-foreground": "#6B7280",
        border: "#E6E8EB",
        primary: "#8B5CF6",
        "primary-foreground": "#FFFFFF",
        accent: "#FB7185",
        error: "#DC2626",
        success: "#059669",
        sage: {
          50: 'oklch(0.98 0.02 146)',
          100: 'oklch(0.94 0.05 146)',
          200: 'oklch(0.88 0.08 146)',
          300: 'oklch(0.8 0.1 146)',
          600: 'oklch(0.55 0.12 155)',
          700: 'oklch(0.48 0.12 155)',
          800: 'oklch(0.38 0.1 155)',
          900: 'oklch(0.28 0.08 155)',
        },
        teal: {
          50: 'oklch(0.97 0.03 168)',
          100: 'oklch(0.93 0.07 168)',
          200: 'oklch(0.87 0.1 168)',
          300: 'oklch(0.78 0.15 168)',
          600: 'oklch(0.52 0.16 168)',
        },
      },
      borderRadius: {
        DEFAULT: "0.5rem",     // 8px base (matches homepage)
        lg: "0.75rem",         // 12px
        xl: "1rem",            // 16px — used frequently on cards
        "2xl": "1.25rem",      // 20px
        "3xl": "1.5rem",       // 24px for larger rounded panels
        full: "9999px",
      },
      boxShadow: {
        // subtle card elevation used throughout the homepage
        "card-sm": "0 6px 18px rgba(14,20,32,0.06)",
        "card-md": "0 10px 30px rgba(14,20,32,0.07)",
        "glow-sage": "0 10px 40px rgba(78, 143, 128, 0.08)",
      },
      spacing: {
        "9": "2.25rem",
        "18": "4.5rem",
      },
      maxWidth: {
        "prose-lg": "70ch", // good for readable assistant responses
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
      },
      transitionTimingFunction: {
        'snappy': 'cubic-bezier(.2,.9,.2,1)',
      },
      keyframes: {
        blobSlow: {
          '0%': { transform: 'translate(0, 0) scale(1)' },
          '50%': { transform: 'translate(10px, -20px) scale(1.03)' },
          '100%': { transform: 'translate(0, 0) scale(1)' },
        },
      },
      animation: {
        'blob-slow': 'blobSlow 10s ease-in-out infinite',
      },
    },
  },
  plugins: [],
};
