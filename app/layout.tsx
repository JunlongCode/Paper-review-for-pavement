import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Pavement / AI — Deep Learning Surface Distress Survey",
  description:
    "An interactive research atlas and open resource library for deep learning in automated pavement surface distress assessment.",
  openGraph: {
    title: "Pavement / AI",
    description: "724 papers. Five research dimensions. One connected map from sensing to deployment.",
    type: "website",
  },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
