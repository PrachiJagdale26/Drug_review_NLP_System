module.exports = {
  content: ["./public/**/*.html", "./frontend/src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ocean: "#0b3c5d",
        mint: "#ecfeff",
        ember: "#ffedd5",
        coral: "#fb7185",
        abyss: "#030711",
        pulse: "#22d3ee",
        medbg: "#f4f8fd"
      },
      fontFamily: {
        display: ["Merriweather", "ui-serif", "Georgia"],
        body: ["Manrope", "ui-sans-serif", "system-ui"]
      },
      boxShadow: {
        soft: "0 16px 34px -26px rgba(15, 23, 42, 0.3)"
      },
      perspective: {
        1000: "1000px"
      }
    }
  },
  plugins: []
};
