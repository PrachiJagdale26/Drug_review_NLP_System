import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MedNLP - Patient Condition Classifier",
  description: "AI-powered drug review analysis and condition prediction",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
