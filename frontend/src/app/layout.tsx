import type { Metadata } from "next";
import { Inter, JetBrains_Mono, Plus_Jakarta_Sans, Space_Grotesk } from "next/font/google";
import "katex/dist/katex.min.css";
import "./globals.css";
import { AppShell } from "@/components/AppShell";

const inter = Inter({ subsets: ["latin"], variable: "--font-inter" });
const jakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700", "800"],
  variable: "--font-jakarta",
});
const spaceGrotesk = Space_Grotesk({
  subsets: ["latin"],
  weight: ["500", "600", "700"],
  variable: "--font-display",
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
      className={`${inter.variable} ${jakarta.variable} ${spaceGrotesk.variable} ${mono.variable} dark`}
    >
      <body className="font-sans antialiased selection:bg-cyan-400/30 selection:text-white">
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
