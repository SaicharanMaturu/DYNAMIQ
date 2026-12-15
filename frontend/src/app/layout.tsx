import type { Metadata } from "next";
import { Inter, JetBrains_Mono, Plus_Jakarta_Sans } from "next/font/google";
import "katex/dist/katex.min.css";
import "./globals.css";
import { AppShell } from "@/components/AppShell";

const inter = Inter({ subsets: ["latin"], variable: "--font-inter" });
const jakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  weight: ["500", "600", "700"],
  variable: "--font-jakarta",
});
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-mono" });

export const metadata: Metadata = {
  title: "DYNAMIQ — Computational Mechanics & AI Discovery",
  description:
    "Intelligent Computational Mechanics: Mathematical Derivation, Physics Simulation, AI Law Discovery, Lagrangian Neural Networks, and Computer Vision Motion Analysis.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html
      lang="en"
      data-theme="obsidian"
      className={`${inter.variable} ${jakarta.variable} ${mono.variable} dark`}
    >
      <body className="font-sans antialiased selection:bg-white/20 selection:text-white">
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
