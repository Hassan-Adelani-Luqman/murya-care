import type { Metadata, Viewport } from "next";
import { Stethoscope } from "lucide-react";
import Link from "next/link";
import { SiteNav } from "@/components/SiteNav";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "MuryaCare", template: "%s · MuryaCare" },
  description:
    "Clinical guidance lookup for community health workers, in English and Hausa, grounded in WHO guidelines.",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="flex min-h-full flex-col">
        <a
          href="#main"
          className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded-md focus:bg-surface focus:p-3 focus:font-semibold"
        >
          Skip to main content
        </a>
        <header className="border-b border-border bg-surface">
          <div className="mx-auto flex w-full max-w-3xl flex-wrap items-center justify-between gap-2 px-4 py-2">
            <Link href="/" className="inline-flex min-h-11 items-center gap-2 text-xl font-bold">
              <Stethoscope aria-hidden="true" className="size-6 text-accent" />
              MuryaCare
            </Link>
            <SiteNav />
          </div>
        </header>
        <aside
          aria-label="Demo notice"
          className="bg-urgent-bg px-4 py-2 text-center text-sm font-medium text-urgent-fg"
        >
          Demo only: decision support, not a diagnosis. Do not use it for real patients.
        </aside>
        <main id="main" className="mx-auto flex w-full max-w-3xl flex-1 flex-col gap-6 px-4 py-6">
          {children}
        </main>
        <footer className="border-t border-border px-4 py-4 text-center text-xs text-muted">
          Answers quote short excerpts from World Health Organization guidelines, each linked
          to its source. Voices: Meta MMS-TTS (CC BY-NC 4.0). No audio is stored.
        </footer>
      </body>
    </html>
  );
}
