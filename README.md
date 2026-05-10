# 电影推荐系统（精简仓库）

由主工程导出，仅包含 Next.js、推荐管线 Python 脚本与 MovieLens 小数据集，**不含论文文档**。

## 目录结构

- `project/project3/`：Next.js、Prisma、Streamlit（运行方式见该目录 [README](project/project3/README.md)）
- `project/project3.1.{1,2,3}/scripts/`：协同过滤与 SVD 相关脚本（由 `ratings_merge` / `dynamic_recommend` 动态加载）
- `data/ml-latest-small/`：需包含 `movies.csv` 与 `ratings.csv`

若缺少 `ratings.csv`，可从 [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/) 下载并解压到 `data/ml-latest-small/`。

## 推送到 GitHub

本目录若已 `git init` 且 `origin` 指向你的仓库，在**本文件夹**打开终端执行：

```powershell
cd $HOME\Desktop\movie-recommendation-system
git push -u origin main
```

若弹出登录或失败：在 GitHub 创建 **Personal Access Token**（Fine-grained 或 classic，需 `Contents: Read and write`），密码处粘贴 token。也可安装 [GitHub Desktop](https://desktop.github.com/) 用图形界面推送。

若远程仓库里已有初始提交（例如创建时勾选了 README），先执行：

```powershell
git pull origin main --allow-unrelated-histories
# 如有冲突，解决后 git add / git commit
git push -u origin main
```

## Vercel 部署（Next.js 部分）

1. 打开 [vercel.com](https://vercel.com)，用 GitHub 登录，**Import** 本仓库。
2. **Root Directory** 填：`project/project3`（必须指向含 `package.json` 的目录）。
3. **Environment Variables** 添加 `DATABASE_URL`：使用云端 PostgreSQL（如 [Neon](https://neon.tech)、[Supabase](https://supabase.com)）提供的连接串；与 `project/project3/.env.example` 说明一致。
4. Deploy。构建会执行 `npm install` 与 `postinstall` 中的 `prisma generate`。
5. 首次连接空数据库时，在本地（或 CI）对同一 `DATABASE_URL` 执行模式同步，例如：

   ```powershell
   cd project/project3
   npx prisma db push
   ```

**说明：** Streamlit 界面不能在同一 Vercel 项目里托管；需要公网 Streamlit 可另用 [Streamlit Community Cloud](https://streamlit.io/cloud) 等。

请勿将含真实密码的 `.env` 提交到仓库（根目录 `.gitignore` 已忽略 `.env`）。
