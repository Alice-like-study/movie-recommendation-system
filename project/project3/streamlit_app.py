"""
电影推荐系统 Streamlit 前端（工作流 3.1.5～3.1.8）。
在仓库根目录 paper/ 下执行:
  pip install -r project/project3/requirements.txt
  streamlit run project/project3/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
_SCRIPTS = _APP_DIR / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import pandas as pd
import streamlit as st

import db
import dynamic_recommend
import metrics_compare
import passwords
import ratings_merge
from db import db_session

st.set_page_config(
    page_title="电影推荐系统",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False, max_entries=64)
def _merged_ratings_cached(
    csv_mtime: float,
    ml_user_id: int,
    overlay_key: tuple[tuple[int, float], ...],
) -> pd.DataFrame:
    """整表读盘 + 清洗代价高；Streamlit 每次交互都会重跑脚本，不可每轮重复执行。"""
    return ratings_merge.merged_ratings(ml_user_id, list(overlay_key))


@st.cache_data(show_spinner=False)
def _movies_dataframe_cached(db_mtime: float) -> pd.DataFrame:
    with db_session() as conn:
        return db.movies_dataframe(conn)


def _overlay_cache_key(overlay: list[tuple[int, float]]) -> tuple[tuple[int, float], ...]:
    return tuple(sorted(overlay, key=lambda x: (x[0], x[1])))


def _init() -> None:
    db.init_db()
    st.session_state.setdefault("_db_ready", True)


def _logout() -> None:
    for k in ("user", "rec_cache_key", "engines"):
        st.session_state.pop(k, None)


def _require_login() -> dict | None:
    u = st.session_state.get("user")
    if not u:
        return None
    with db_session() as conn:
        row = db.get_user_by_id(conn, int(u["id"]))
    if not row:
        _logout()
        return None
    return row


def _title_map(conn, mids: list[int]) -> dict[int, str]:
    if not mids:
        return {}
    q = ",".join("?" * len(mids))
    cur = conn.execute(
        f"SELECT movie_id, title FROM movies WHERE movie_id IN ({q})", mids
    )
    return {int(r[0]): str(r[1]) for r in cur.fetchall()}


def _recs_table(conn, items: list[tuple[int, float]]) -> pd.DataFrame:
    titles = _title_map(conn, [m for m, _ in items])
    return pd.DataFrame(
        [
            {
                "电影ID": m,
                "片名": titles.get(m, f"未知电影 (ID:{m})"),
                "预测评分": round(s, 3),
            }
            for m, s in items
        ]
    )


def main() -> None:
    _init()

    st.sidebar.title("电影推荐系统")
    st.sidebar.caption("协同过滤 · 矩阵分解 · MovieLens small")

    user = st.session_state.get("user")

    if not user:
        st.sidebar.subheader("登录")
        u1 = st.sidebar.text_input("用户名", key="login_user")
        p1 = st.sidebar.text_input("密码", type="password", key="login_pass")
        if st.sidebar.button("登录", use_container_width=True):
            if not u1.strip() or not p1:
                st.sidebar.error("请输入用户名和密码")
            else:
                try:
                    with db_session() as conn:
                        row = db.get_user_by_username(conn, u1.strip())
                    if not row or not passwords.verify_password(p1, row["password_hash"]):
                        st.sidebar.error("用户名或密码错误")
                    else:
                        st.session_state["user"] = {
                            "id": row["id"],
                            "username": row["username"],
                            "ml_user_id": row["ml_user_id"],
                        }
                        st.session_state.pop("engines", None)
                        st.session_state.pop("rec_cache_key", None)
                        st.rerun()
                except Exception as e:
                    st.sidebar.error(str(e))

        st.sidebar.subheader("注册")
        u2 = st.sidebar.text_input("新用户名", key="reg_user")
        p2 = st.sidebar.text_input("新密码（≥6 位）", type="password", key="reg_pass")
        p2b = st.sidebar.text_input("确认密码", type="password", key="reg_pass2")
        if st.sidebar.button("注册", use_container_width=True):
            try:
                name = db.validate_username(u2)
                if len(p2) < 6:
                    raise ValueError("密码至少 6 位")
                if p2 != p2b:
                    raise ValueError("两次密码不一致")
                ph = passwords.hash_password(p2)
                with db_session() as conn:
                    uid_new = db.create_user(conn, name, ph)
                    row = db.get_user_by_id(conn, uid_new)
                st.session_state["user"] = {
                    "id": row["id"],
                    "username": row["username"],
                    "ml_user_id": row["ml_user_id"],
                }
                st.session_state.pop("engines", None)
                st.session_state.pop("rec_cache_key", None)
                st.sidebar.success("注册成功，已自动登录")
                st.rerun()
            except Exception as e:
                st.sidebar.error(str(e))
    else:
        st.sidebar.success(f"已登录：**{user['username']}**")
        st.sidebar.caption(f"绑定 MovieLens userId = `{user['ml_user_id']}`（推荐矩阵用）")
        if st.sidebar.button("退出登录", use_container_width=True):
            _logout()
            st.rerun()

    if not st.session_state.get("user"):
        st.title("电影推荐系统")
        st.info("请先在左侧边栏 **注册或登录** 以使用完整功能。")
        st.markdown(
            """
#### 功能概览
| 模块 | 说明 |
|------|------|
| **电影浏览** | 列表展示、标题搜索、类型多选筛选 |
| **个性化推荐** | User-CF 与 SVD 双算法，可切换 Top-N |
| **用户评分** | 写入数据库，与 MovieLens 合并后全量重训模型 |
| **算法对比** | 并列推荐列表 + 测试集 RMSE / MAE 对比 |
            """
        )
        return

    me = _require_login()
    if not me:
        st.error("会话失效，请重新登录")
        return

    uid = int(me["id"])
    ml_uid = int(me["ml_user_id"])

    tab_home, tab_movies, tab_rec, tab_cmp = st.tabs(
        ["首页", "电影浏览", "个性化推荐", "算法对比"]
    )

    with tab_home:
        st.title(f"欢迎，{user['username']}")
        with db_session() as conn:
            n_m = conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
            n_r = conn.execute(
                "SELECT COUNT(*) FROM ratings WHERE user_id = ?", (uid,)
            ).fetchone()[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("库内电影数", f"{n_m:,}")
        c2.metric("我的评分数", n_r)
        c3.metric("绑定 ML 用户", f"#{ml_uid}")
        st.markdown(
            "> 切换到 **电影浏览** 查找影片并评分，**个性化推荐** 查看 Top-N 推荐列表，"
            "**算法对比** 查看双算法推荐差异与误差指标。"
        )

    with tab_movies:
        st.title("电影浏览与搜索")
        mdf = _movies_dataframe_cached(db.DEFAULT_DB_PATH.stat().st_mtime)
        q = st.text_input("标题关键词（不区分大小写）", "")
        all_genres = sorted(
            {
                g.strip()
                for s in mdf["genres"].dropna()
                for g in str(s).split("|")
                if g.strip()
            }
        )
        pick = st.multiselect("类型筛选（多选交集）", all_genres, default=[])
        df = mdf.copy()
        if q.strip():
            mask = df["title"].str.lower().str.contains(q.strip().lower(), na=False)
            df = df.loc[mask]
        if pick:
            for g in pick:
                df = df[df["genres"].str.contains(g, regex=False, na=False)]
        st.caption(f"当前显示 {len(df)} 部")
        n_rows = len(df)
        cap = min(200, n_rows)
        if n_rows <= 1:
            show = n_rows
        else:
            lo = 10 if cap > 10 else 1
            if lo >= cap:
                lo = cap - 1
            default = min(30, cap)
            default = max(lo, min(default, cap))
            show = st.slider("表格显示行数", lo, cap, default)
        st.dataframe(
            df.head(show)[["movie_id", "title", "genres"]],
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.subheader("提交评分")
        with st.container(border=True):
            c1, c2, c3 = st.columns([2, 2, 1])
            with c1:
                mid_in = st.number_input(
                    "电影 ID", min_value=1, value=1, step=1
                )
            with c2:
                rt_in = st.slider(
                    "评分", min_value=0.5, max_value=5.0, value=4.0, step=0.1,
                    format="%.1f",
                )
            with c3:
                st.write("")
                st.write("")
                if st.button("提交评分", type="primary", use_container_width=True):
                    try:
                        with db_session() as conn:
                            db.upsert_rating(conn, uid, int(mid_in), float(rt_in))
                        st.session_state.pop("engines", None)
                        st.session_state.pop("rec_cache_key", None)
                        st.success("已保存，推荐模型将在下次加载时使用新数据。")
                    except Exception as e:
                        st.error(str(e))

        with db_session() as conn:
            hist = db.list_user_ratings(conn, uid)
            mids_hist = [h["movie_id"] for h in hist]
            tmap = _title_map(conn, mids_hist)
        if hist:
            st.divider()
            st.subheader("我的评分记录")
            _RATING_MIN, _RATING_MAX, _RATING_STEP = 0.5, 5.0, 0.1

            filt = st.text_input(
                "搜索记录",
                "",
                key="ratings_filter_q",
                placeholder="输入片名关键词或电影 ID …",
                help="留空显示全部；输入会匹配片名（不区分大小写）或完全匹配电影 ID。",
            )
            fq = filt.strip().lower()
            display_rows = []
            for h in hist:
                title = tmap.get(h["movie_id"], f"未知电影 (ID:{h['movie_id']})")
                mid_s = str(h["movie_id"])
                if fq and fq not in title.lower() and fq != mid_s:
                    continue
                display_rows.append(
                    {
                        "电影ID": h["movie_id"],
                        "片名": title,
                        "评分": h["rating"],
                        "更新时间": h["updated_at"],
                    }
                )
            if not display_rows:
                st.info("无匹配记录，可清空筛选条件。")
            else:
                st.caption(f"共 {len(display_rows)} / {len(hist)} 条")
                st.dataframe(
                    pd.DataFrame(display_rows),
                    use_container_width=True,
                    hide_index=True,
                )

            def _rating_row_label(h: dict) -> str:
                t = tmap.get(h["movie_id"], f"未知电影 (ID:{h['movie_id']})")
                return f"{t} （电影 ID {h['movie_id']}）· 当前 {h['rating']}"

            row_labels = [_rating_row_label(h) for h in hist]
            label_to_mid = {lab: int(h["movie_id"]) for lab, h in zip(row_labels, hist)}
            mid_to_rating = {int(h["movie_id"]): float(h["rating"]) for h in hist}

            col_edit, col_del = st.columns(2)

            with col_edit:
                with st.container(border=True):
                    st.markdown("**修改评分**")
                    edit_lab = st.selectbox(
                        "选择记录",
                        row_labels,
                        key="rating_edit_pick",
                        label_visibility="collapsed",
                    )
                    mid_edit = label_to_mid[edit_lab]
                    cur_edit = mid_to_rating[mid_edit]
                    snap = max(_RATING_MIN, min(_RATING_MAX, round(cur_edit, 1)))
                    rt_edit = st.slider(
                        "新评分",
                        min_value=_RATING_MIN, max_value=_RATING_MAX,
                        value=snap, step=_RATING_STEP, format="%.1f",
                        key="rating_edit_slider",
                    )
                    if st.button("保存修改", key="rating_edit_save",
                                 use_container_width=True):
                        try:
                            with db_session() as conn:
                                db.upsert_rating(conn, uid, mid_edit, float(rt_edit))
                            st.session_state.pop("engines", None)
                            st.session_state.pop("rec_cache_key", None)
                            st.success("已更新评分。")
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))

            with col_del:
                with st.container(border=True):
                    st.markdown("**删除记录**")
                    del_lab = st.selectbox(
                        "选择记录",
                        row_labels,
                        key="rating_del_pick",
                        label_visibility="collapsed",
                    )
                    mid_del = label_to_mid[del_lab]
                    st.write("")
                    if st.button("删除此条", type="secondary",
                                 key="rating_del_btn", use_container_width=True):
                        with db_session() as conn:
                            ok = db.delete_rating(conn, uid, mid_del)
                        if ok:
                            st.session_state.pop("engines", None)
                            st.session_state.pop("rec_cache_key", None)
                            st.success("已删除。")
                            st.rerun()
                        else:
                            st.warning("未删除任何行（可能已被删除）。")
        else:
            st.caption("暂无评分记录，可在上方提交评分。")

    with tab_rec:
        st.title("个性化推荐")
        with db_session() as conn:
            overlay = db.overlay_tuples(conn, uid)
        top_n = st.slider("Top-N", 5, 30, 10)
        algo = st.radio("算法", ("User-CF（3.1.2）", "SVD（3.1.3）", "两者并列"), horizontal=True)

        key = (ml_uid, tuple(sorted(overlay)))
        if st.button("生成推荐", type="primary"):
            st.session_state["rec_force"] = True

        if st.session_state.pop("rec_force", False):
            with st.spinner("正在构建评分矩阵并训练模型（首次可能需十余秒）…"):
                merged = _merged_ratings_cached(
                    ratings_merge.RATINGS_CSV.stat().st_mtime,
                    ml_uid,
                    _overlay_cache_key(overlay),
                )
                st.session_state["engines"] = dynamic_recommend.SessionRecommenders(merged)
                st.session_state["rec_cache_key"] = key

        eng = st.session_state.get("engines")
        if eng is not None:
            with db_session() as conn:
                if algo.startswith("User"):
                    recs = eng.recommend_cf(ml_uid, top_n)
                    st.subheader("User-based CF Top-N")
                    st.dataframe(
                        _recs_table(conn, recs), use_container_width=True, hide_index=True
                    )
                elif algo.startswith("SVD"):
                    recs = eng.recommend_svd(ml_uid, top_n)
                    st.subheader("SVD Top-N")
                    st.dataframe(
                        _recs_table(conn, recs), use_container_width=True, hide_index=True
                    )
                else:
                    c1, c2 = st.columns(2)
                    r1 = eng.recommend_cf(ml_uid, top_n)
                    r2 = eng.recommend_svd(ml_uid, top_n)
                    with c1:
                        st.markdown("**User-CF**")
                        st.dataframe(
                            _recs_table(conn, r1), use_container_width=True, hide_index=True
                        )
                    with c2:
                        st.markdown("**SVD**")
                        st.dataframe(
                            _recs_table(conn, r2), use_container_width=True, hide_index=True
                        )
        else:
            st.caption("点击「生成推荐」加载模型；提交新评分后请再次点击以使用新数据。")

    with tab_cmp:
        st.title("算法对比")
        st.caption(
            "左：User-CF 与 SVD 的 Top-N 并列；右：在合并后的评分表上划分测试集，"
            "用 Surprise **User-KNN** 与 **SVD** 计算 RMSE/MAE（与 4.5.5 指标对比表述一致）。"
        )
        with db_session() as conn:
            overlay = db.overlay_tuples(conn, uid)
        merged = _merged_ratings_cached(
            ratings_merge.RATINGS_CSV.stat().st_mtime,
            ml_uid,
            _overlay_cache_key(overlay),
        )

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("推荐列表对比（Top-10）")
            if st.button("加载并列推荐", key="cmp_recs"):
                with st.spinner("训练中…"):
                    eng = dynamic_recommend.SessionRecommenders(merged)
                    r_cf = eng.recommend_cf(ml_uid, 10)
                    r_svd = eng.recommend_svd(ml_uid, 10)
                st.session_state["cmp_cf"] = r_cf
                st.session_state["cmp_svd"] = r_svd
            if st.session_state.get("cmp_cf") and st.session_state.get("cmp_svd"):
                with db_session() as conn:
                    t_cf = _recs_table(conn, st.session_state["cmp_cf"])
                    t_svd = _recs_table(conn, st.session_state["cmp_svd"])
                st.markdown("**User-CF**")
                st.dataframe(t_cf, use_container_width=True, hide_index=True)
                st.markdown("**SVD**")
                st.dataframe(t_svd, use_container_width=True, hide_index=True)

        with c2:
            st.subheader("RMSE / MAE（测试集）")
            # 按钮 key 不可与存放结果的字典共用 session_state 键，否则 Streamlit
            # 会把该键绑定为 bool，写入 dict 会报错；读取时也会把 bool 当 dict 用。
            if st.button("计算指标", key="btn_cmp_metrics"):
                try:
                    with st.spinner("划分训练/测试并拟合…"):
                        m_calc = metrics_compare.surprise_metrics_compare(merged)
                    st.session_state["cmp_metrics_result"] = m_calc
                except Exception as e:
                    st.error(f"计算失败（数据过稀或近邻不足）：{e}")
            m = st.session_state.get("cmp_metrics_result")
            if isinstance(m, dict):
                chart = pd.DataFrame(
                    {
                        "User-KNN": [m["user_based_knn"]["rmse"], m["user_based_knn"]["mae"]],
                        "SVD": [m["svd"]["rmse"], m["svd"]["mae"]],
                    },
                    index=["RMSE", "MAE"],
                )
                st.bar_chart(chart)


if __name__ == "__main__":
    main()
