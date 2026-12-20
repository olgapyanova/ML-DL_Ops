import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Анализ предсказаний", layout="wide")
st.title("🏠 Airbnb Rent Prediction — анализ инференса")
st.caption("Загрузите CSV с предсказаниями модели. Если в файле есть колонка price - будут посчитаны и метрики качества")

PRED_COL = "predicted_price"  # колонка с предсказаниями
TRUE_COL = "price"            # колонка с истинными ценами (опционально)


def read_predictions(uploaded_file) -> pd.DataFrame:
    """читает CSV и возвращает df: pred — предсказания, true — реальные цены (если есть)"""
    df = pd.read_csv(uploaded_file)
    if PRED_COL in df.columns:
        pred = df[PRED_COL].astype(float)
    else:
        # числовая колонка с 'pred' или 'price' в названии, иначе первая числовая
        num_cols = df.select_dtypes(include=np.number).columns
        named = [c for c in num_cols if any(k in c.lower() for k in ("pred", "price"))]
        col = named[0] if named else (num_cols[0] if len(num_cols) else None)
        if col is None:
            raise ValueError("В CSV нет числовой колонки с предсказаниями.")
        pred = df[col].astype(float)
    out = pd.DataFrame({"pred": pred.to_numpy()})
    if TRUE_COL in df.columns:
        out["true"] = pd.to_numeric(df[TRUE_COL], errors="coerce").to_numpy()
    return out

def describe(s: pd.Series) -> dict:
    return {
        "Число объектов": len(s),
        "Среднее": round(s.mean(), 2),
        "Медиана": round(s.median(), 2),
        "Std": round(s.std(), 2),
        "Минимум": round(s.min(), 2),
        "25%": round(s.quantile(0.25), 2),
        "75%": round(s.quantile(0.75), 2),
        "Максимум": round(s.max(), 2)}

def metrics(d: pd.DataFrame) -> dict:
    """метрики на парах предсказание–реальность"""
    dd = d.dropna(subset=["true"])
    dd = dd[dd["true"] > 0]
    err = dd["pred"] - dd["true"]
    denom = ((dd["true"] - dd["true"].mean()) ** 2).sum()
    r2 = 1 - (err ** 2).sum() / denom if denom > 0 else np.nan
    return {
        "MAE, £": round(err.abs().mean(), 2),
        "RMSE, £": round(np.sqrt((err ** 2).mean()), 2),
        "R²": round(r2, 3),
        "MAPE, %": round((err.abs() / dd["true"]).mean() * 100, 1)}

col_base, col_new = st.columns(2)
with col_base:
    base_file = st.file_uploader("CSV: базовая выборка", type="csv", key="base")
with col_new:
    new_file = st.file_uploader("CSV: новая выборка", type="csv", key="new")

if base_file is None and new_file is None:
    st.info("Загрузите CSV, чтобы увидеть статистики и графики")
    st.stop()

base_s = read_predictions(base_file) if base_file else None
new_s = read_predictions(new_file) if new_file else None
samples = [(name, d) for name, d in [("Базовая", base_s), ("Новая", new_s)] if d is not None]

# статистика
st.subheader("Статистики предсказаний")
stats = pd.DataFrame({name: describe(d["pred"]) for name, d in samples})
st.dataframe(stats, width="stretch")

# визуализация распределения предсказаний
st.subheader("Распределение предсказаний")
plot_df = pd.concat(
    [pd.DataFrame({"pred": d["pred"].to_numpy(), "Выборка": name}) for name, d in samples],
    ignore_index=True)

fig_hist = px.histogram(
    plot_df, x="pred", color="Выборка", nbins=50, barmode="overlay",
    opacity=0.6)

fig_hist.update_layout(legend_title_text="Выборка", xaxis_title="Предсказанная цена, £")
st.plotly_chart(fig_hist, width="stretch")

# сравнение предсказаний с реальностью
with_true = [(name, d) for name, d in samples if "true" in d.columns]
if with_true:
    st.subheader("Оценка качества предсказаний")

    # Таблица метрик
    metr = pd.DataFrame({name: metrics(d) for name, d in with_true})
    st.dataframe(metr, width="stretch")

    #наложение распределений
    comp_frames = []
    for name, d in with_true:
        comp_frames.append(pd.DataFrame({"Цена": d["pred"], "Тип": "Предсказание", "Выборка": name}))
        comp_frames.append(pd.DataFrame({"Цена": d["true"], "Тип": "Реальность", "Выборка": name}))
    comp_df = pd.concat(comp_frames, ignore_index=True)

    fig_comp = px.histogram(
        comp_df, x="Цена", color="Тип",
        facet_col="Выборка" if len(with_true) > 1 else None,
        nbins=50, barmode="overlay", opacity=0.6)

    st.plotly_chart(fig_comp, width="stretch")

    # Диаграмма рассеяния: предсказание против реальной цены
    sc_frames = []
    for name, d in with_true:
        dd = d.dropna(subset=["true"])
        sc_frames.append(pd.DataFrame({
            "Реальная цена": dd["true"].to_numpy(),
            "Предсказание": dd["pred"].to_numpy(),
            "Выборка": name}))

    sc_df = pd.concat(sc_frames, ignore_index=True)

    fig_sc = px.scatter(
        sc_df, x="Реальная цена", y="Предсказание", opacity=0.4,
        color="Выборка" if len(with_true) > 1 else None)

    lo = float(min(sc_df["Реальная цена"].min(), sc_df["Предсказание"].min()))
    hi = float(max(sc_df["Реальная цена"].max(), sc_df["Предсказание"].max()))
    fig_sc.add_shape(
        type="line", x0=lo, y0=lo, x1=hi, y1=hi,
        line=dict(dash="dash", color="grey"))

    st.plotly_chart(fig_sc, width="stretch")

# сравнение выборок
if base_s is not None and new_s is not None:
    st.subheader("Сравнение выборок")
    diff_mean = new_s["pred"].mean() - base_s["pred"].mean()
    st.markdown(
        f"Разница средних (новая − базовая): **{diff_mean:+.2f}**, "
        f"медиан: **{new_s['pred'].median() - base_s['pred'].median():+.2f}**.")