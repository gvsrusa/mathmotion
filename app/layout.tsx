import type { Metadata, Viewport } from "next";
import { JetBrains_Mono } from "next/font/google";
import "./globals.css";
import { Providers } from "@/components/ui/Providers";
import { Header } from "@/components/ui/Header";
import { SaveOffline } from "@/components/ui/SaveOffline";
import { BackToTop } from "@/components/ui/ScrollNav";
import { t } from "@/lib/i18n";

// Body text uses the system UI font (no web-font swap → faster LCP); mono is for math-ish labels.
const mono = JetBrains_Mono({ variable: "--font-mono-face", subsets: ["latin"] });

export const metadata: Metadata = {
  title: { default: `${t("site.name")} — ${t("site.tagline")}`, template: `%s · ${t("site.name")}` },
  description: "Interactive visual math from counting to quantum. Every concept has a live visual you can poke.",
  manifest: "/manifest.webmanifest",
  icons: { icon: "/icons/icon.svg", apple: "/icons/icon-192.png" },
};

export const viewport: Viewport = {
  themeColor: "#000000",
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
};

// Runs before paint so the saved theme / motion choice never flashes. Dark is the default look.
const prefsScript = `try{var d=document.documentElement,t=localStorage.getItem("mm:theme"),m=localStorage.getItem("mm:motion");if(t)d.dataset.theme=t;if(m&&m!=="auto")d.dataset.motion=m}catch(e){}`;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${mono.variable} antialiased`} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: prefsScript }} />
      </head>
      <body className="flex min-h-dvh flex-col font-sans">
        <Providers>
          <Header />
          <main id="main" className="flex-1">
            {children}
          </main>
          <footer className="border-t border-line px-4 py-6 text-center text-xs text-muted">
            {t("site.name")} · {t("site.tagline")} · <SaveOffline />
          </footer>
          <BackToTop />
        </Providers>
      </body>
    </html>
  );
}
