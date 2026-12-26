import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import SeasonalSnowfall from "@/components/ui/SeasonalSnowfall";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: {
    default: "Face Mask Detection",
    template: "%s | Face Mask Detection",
  },

  description:
    "Detect face masks in real-time using your webcam and CCTV footage.",

  verification: {
    google: "ZUX-630HOY-xmkRc6Hvb84RfQGlFVKi2ZB_XUqVFjGE",
  },

  icons: {
    icon: [
      { url: "/favicon.png", type: "image/x-icon" },
      { url: "/favicon.png", type: "image/png", sizes: "512x512" },
    ],
    shortcut: "/favicon.png",
    apple: "/favicon.png",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full`}
      suppressHydrationWarning
    >
      <body className="min-h-full flex flex-col antialiased bg-black text-white">
        <SeasonalSnowfall />
        {children}
      </body>
    </html>
  );
}
