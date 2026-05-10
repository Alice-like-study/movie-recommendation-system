import type { Metadata } from "next";
import { AntdRegistry } from "@ant-design/nextjs-registry";
import "./globals.css";

export const metadata: Metadata = {
  title: "project3 — 推荐系统相关",
  description: "电影推荐系统：Streamlit 主界面；本站点为说明与脚手架",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-CN" className="h-full antialiased">
      <body className="min-h-full flex flex-col font-sans">
        <AntdRegistry>{children}</AntdRegistry>
      </body>
    </html>
  );
}
