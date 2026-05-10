import path from "node:path";
import { fileURLToPath } from "node:url";
import type { NextConfig } from "next";

const projectRoot = path.dirname(fileURLToPath(import.meta.url));

const nextConfig: NextConfig = {
  reactCompiler: true,
  /** 本仓库根目录另有 package-lock.json 时，固定 Turbopack 根为当前应用目录，避免误判 workspace root */
  turbopack: {
    root: projectRoot,
  },
  /**
   * 用局域网 IP（如 http://192.168.1.91:20045）打开时，开发模式下的 HMR / _next 资源默认会被拦截；
   * 在此列出允许的主机名（与 Origin 中的 hostname 一致，不含端口）。
   * 本机请优先使用 http://localhost:20045，可不必改此项。
   */
  allowedDevOrigins: ["192.168.1.91"],
};

export default nextConfig;
