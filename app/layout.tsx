import type { Metadata, Viewport } from "next";
import { THEME_BOOT_SCRIPT } from "@/components/visualizer/theme";
import "./globals.css";

export const metadata: Metadata = {
  title: "Audio frequency visualizer",
  description:
    "Upload a music file or use your microphone to see which frequencies are present.",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: [
    { media: "(prefers-color-scheme: dark)", color: "#0b0d12" },
    { media: "(prefers-color-scheme: light)", color: "#f5f7fb" },
  ],
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    // data-theme is set by the boot script before React hydrates.
    <html lang="en" data-theme="dark" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_BOOT_SCRIPT }} />
      </head>
      <body>{children}</body>
    </html>
  );
}

// we are creating coding platform for enterprices where many people are using AI agents to build things, each person can be using their coding platform,  we plan to create a new kind of code editor for mac or windows where, UI looks like claude code, left side chats based on projects, person can add new sessions into each project as well just like claude code, keep the sidebar of the chat on the right side,
