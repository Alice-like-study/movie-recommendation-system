# project3 — 用户模块、电影浏览、评分与 Streamlit 前端（工作流 3.1.5～3.1.8）

## 功能

| 模块 | 说明 |
|------|------|
| 用户 | 注册 / 登录；密码 PBKDF2 存储；`st.session_state` 会话 |
| 电影 | 从 `movies.csv` 导入 SQLite；标题搜索、类型多选筛选 |
| 评分 | 写入 `ratings` 表；列表可追溯；与 MovieLens 合并后驱动推荐 |
| 推荐界面 | User-CF（3.1.2）与 SVD（3.1.3）切换与并列；算法对比页含 RMSE/MAE 柱状图 |

## 运行

在仓库根目录 `paper/` 下：

```bash
pip install -r project/project3/requirements.txt
streamlit run project/project3/streamlit_app.py
```

**Windows（`scikit-surprise`）两条路，二选一：**

1. **pip + MSVC（与官方文档一致）**  
   - 安装 [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)，勾选工作负载 **「使用 C++ 的桌面开发」**（或至少 MSVC v143 与 Windows SDK），装完后**新开终端**。  
   - **NumPy 版本**：`scikit-surprise` 1.1.x 与 **NumPy 2** 不兼容，`requirements.txt` 已约束 `numpy<2`；若曾单独升级过 NumPy，请执行 `py -3.11 -m pip install "numpy>=1.24,<2"` 后再跑应用。  
   - 使用 **Python 3.11** 安装依赖（本仓库在仅 pip 时比默认 3.12 更省事）：  
     `py -3.11 -m pip install -r project/project3/requirements.txt`  
   - 启动：`py -3.11 -m streamlit run project/project3/streamlit_app.py`  
   - 无界面验收：`py -3.11 project/project3/scripts/smoke_check.py`

2. **conda-forge（免本地编译，推荐未装 VS 的机器）**  
   若不想装 MSVC，在仓库根目录使用 **conda-forge** 环境（仅 `conda-forge` 通道，无需接受 Anaconda `defaults` 条款）：

```powershell
# 若尚未创建 conda-env，且已安装 Miniconda/Conda：
conda create -y -p ./conda-env --override-channels -c conda-forge python=3.11 scikit-surprise pandas scipy numpy streamlit
.\conda-env\python.exe -m pip install -U "streamlit>=1.28" "click>=8"
.\conda-env\Scripts\activate
streamlit run project/project3/streamlit_app.py
```

若本机已由脚本生成 `conda-env`，直接激活后运行最后一行即可；亦可用完整路径：`.\conda-env\python.exe -m streamlit run project/project3/streamlit_app.py`。

可选（联调 3.1.9 / 无界面验收）：在 `paper/` 根目录执行 `python project/project3/scripts/smoke_check.py`（Windows 上与 Streamlit 一致，建议 `py -3.11 ...`），检查数据库、合并评分与 CF/SVD 管线；**须已安装 `scikit-surprise`**。

依赖数据：`data/ml-latest-small/ratings.csv` 与 `movies.csv`。首次运行会在 `data/recommender_app.db` 创建 SQLite 并导入电影表。

### 仅导出电影系统到单独 GitHub 仓库（不含论文）

若主仓库里还有 `docs/`、`final/` 等论文材料，只想把**本系统**拷到独立文件夹再 `git init` / `git push`，可在主仓库根目录执行：

```powershell
.\scripts\export_movie_system_for_github.ps1
```

默认会在**桌面**生成 `movie-recommend-system-publish/`，内含 `project/project3`、`project/project3.1.1～3` 脚本目录与 `data/ml-latest-small`（不含 `node_modules`、不含 `.env` 与 `.db`）。目录层级与现在在 `paper/` 下一致，现有 Python 脚本里的仓库根路径（`parents[3]`）在精简库里仍然成立。

导出目录内自带 `README.md`，说明如何从 MovieLens 补全缺的 `ratings.csv`（若打包时仍未放入该文件）。若要指定输出路径或覆盖已存在目录：`.\scripts\export_movie_system_for_github.ps1 -OutDir D:\repos\movie-app -Force`。

## 设计要点（供第四章 4.5.4 / 4.5.5 表述）

1. **用户与 MovieLens 绑定**：每名注册用户自动分配一个**尚未被占用**的、在 `ratings.csv` 中出现过的 `userId`，保证 CF/SVD 在矩阵中有历史行为；应用账号与 `ml_user_id` 一一对应，见 `users` 表。
2. **评分反馈策略**：应用内评分存于 `ratings` 表。合并时：对当前用户的 `(movieId)`，**以应用内记录覆盖** MovieLens 中同键记录，再与其余 CSV 数据拼接并去重（`keep=last`），然后 **全量重建** User-CF 与 SVD（演示规模可接受；论文中可写为「增量数据触发重训」或「离线定时重训」的简化实现）。
3. **指标对比图**：推荐列表使用自研 User-CF 与 Surprise SVD；**RMSE/MAE** 在「算法对比」页通过 Surprise **User-KNN** 与 **SVD** 在同一随机划分上计算，与协同过滤族 / 矩阵分解族对比的叙述一致。

## 目录

```
project/project3/
  streamlit_app.py      # 入口
  requirements.txt
  README.md
  用户与前端模块.md     # 与验收项对照
  scripts/
    db.py               # SQLite 与 ORM 式 CRUD
    passwords.py
    ratings_merge.py    # MovieLens + 应用内评分合并
    dynamic_recommend.py
    metrics_compare.py
    smoke_check.py      # 命令行冒烟（不含 Streamlit）
```

## 验收对照（工作流 3）

- **3.1.5**：非法用户名/密码校验；`users` 表与登录态一致。
- **3.1.6**：列表、搜索、类型筛选可演示。
- **3.1.7**：评分入库、历史可查；合并后重新「生成推荐」可见反馈。
- **3.1.8**：首页 / 浏览 / 推荐 / 算法对比（列表 + 指标图）。

联调全流程（3.1.9）见工作流清单：登录 → 浏览 → 推荐 → 评分 → 切换算法/对比。
