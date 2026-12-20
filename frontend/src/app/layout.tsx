import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MuryaCare",
  description:
    "Clinical guidance lookup for community health workers, in English and Hausa.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="flex min-h-full flex-col">{children}</body>
    </html>
  );
}
