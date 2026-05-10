import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "电影推荐系统 — 入口说明",
  description: "Next.js 占位页；推荐系统使用 Streamlit",
};

export default function Home() {
  return (
    <div className="flex min-h-full flex-col items-center justify-center bg-zinc-50 px-6 py-16 dark:bg-zinc-950">
      <main className="w-full max-w-lg rounded-2xl border border-zinc-200 bg-white p-8 shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
        <p className="text-sm font-medium text-amber-700 dark:text-amber-400">
          本页为 Next.js 占位说明（端口 20045）。毕业论文中的交互推荐系统由 Streamlit 提供。
        </p>
        <h1 className="mt-4 text-2xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-50">
          打开推荐系统
        </h1>
        <ol className="mt-6 list-decimal space-y-4 pl-5 text-zinc-700 dark:text-zinc-300">
          <li>
            在终端进入本目录{" "}
            <code className="rounded bg-zinc-100 px-1.5 py-0.5 text-sm dark:bg-zinc-800">
              project/project3
            </code>
            ，执行：
            <pre className="mt-2 overflow-x-auto rounded-lg bg-zinc-900 p-3 text-sm text-zinc-100">
              npm run streamlit
            </pre>
            <p className="mt-2 text-sm text-zinc-600 dark:text-zinc-400">
              （等价于在仓库根目录执行{" "}
              <code className="rounded bg-zinc-100 px-1 py-0.5 text-xs dark:bg-zinc-800">
                py -3.11 -m streamlit run project/project3/streamlit_app.py
              </code>
              ）
            </p>
          </li>
          <li>
            浏览器访问默认地址{" "}
            <a
              className="font-medium text-blue-600 underline-offset-2 hover:underline dark:text-blue-400"
              href="http://localhost:8501"
            >
              http://localhost:8501
            </a>
          </li>
        </ol>
        <p className="mt-6 border-t border-zinc-200 pt-6 text-sm text-zinc-600 dark:border-zinc-700 dark:text-zinc-400">
          若仅需本说明页：在同一目录执行{" "}
          <code className="rounded bg-zinc-100 px-1.5 py-0.5 dark:bg-zinc-800">
            npm run dev
          </code>
          后再访问当前端口；此前出现「拒绝连接」是因为尚未启动对应服务。
        </p>
      </main>
    </div>
  );
}
