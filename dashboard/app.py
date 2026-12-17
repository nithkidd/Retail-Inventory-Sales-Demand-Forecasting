from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

ALL = "All stores"
EXAMPLE_STOCK_WEEKS = 3      # the example stock is 3 average weeks of sales

st.set_page_config(page_title="Retail sales forecast", layout="wide")

# one color per meaning, the same on every tab
DARK = st.context.theme.type == "dark"
ACTUAL_COLOR = "#338ced" if DARK else "#257de0"
FORECAST_COLOR = "#e76624" if DARK else "#f47230"


# ---------- data ----------

def to_monthly(data, column):
    """Same rule as lightgbm_model.ipynb: split each week equally over its 7 days."""
    days = pd.concat([data[["Store", column]].assign(Date=data.Date - pd.Timedelta(days=k))
                      for k in range(7)])
    days[column] = days[column] / 7
    month = days.Date.dt.to_period("M").rename("Month")
    return days.groupby(["Store", month])[column].sum().reset_index()


@st.cache_data
def load_data():
    history = pd.read_csv(PROCESSED / "features_all.csv", parse_dates=["Date"],
                          usecols=["Store", "Date", "Weekly_Sales"])
    history = history.rename(columns={"Weekly_Sales": "Sales"})
    weekly = pd.read_csv(RESULTS / "forecast_weekly_2023_2025.csv", parse_dates=["Date"])
    weekly = weekly.rename(columns={"Forecast": "Sales"})

    # full months only: the first and last month of the history are not complete
    past_monthly = to_monthly(history, "Sales")
    past_monthly = past_monthly[past_monthly.Month.between(pd.Period("2020-03"), pd.Period("2022-09"))]
    past_monthly = past_monthly.assign(Date=past_monthly.Month.dt.to_timestamp()).drop(columns="Month")

    monthly = pd.read_csv(RESULTS / "forecast_monthly_2023_2025.csv")
    monthly = monthly.assign(Date=pd.to_datetime(monthly.Month + "-01"), Sales=monthly.Forecast)
    monthly = monthly[["Store", "Date", "Sales"]]

    scores = pd.concat([pd.read_csv(RESULTS / "results_lr_rf.csv"),
                        pd.read_csv(RESULTS / "results_lgbm.csv")], ignore_index=True)
    validation = pd.read_csv(RESULTS / "val_predictions_lgbm.csv", parse_dates=["Date"])
    return history, weekly, past_monthly, monthly, scores, validation


def pick(data, store):
    return data if store == ALL else data[data.Store == store]


def total(data, column="Sales"):
    return data.groupby("Date")[column].sum()


# ---------- formatting ----------

def money(value):
    if abs(value) >= 1e9:
        return f"${value / 1e9:,.2f}B"
    return f"${value / 1e6:,.1f}M"


def line_chart(lines, date_format):
    """lines: list of (name, series, color)"""
    fig = go.Figure()
    for name, series, color in lines:
        fig.add_scatter(x=series.index, y=series, name=name, mode="lines",
                        line=dict(color=color, width=2), hovertemplate="$%{y:,.0f}")
    fig.update_layout(height=420, hovermode="x unified", margin=dict(l=0, r=0, t=30, b=0),
                      legend=dict(orientation="h", y=1.1, x=0))
    fig.update_yaxes(tickprefix="$", rangemode="tozero")
    fig.update_xaxes(hoverformat=date_format)
    return fig


def store_bars(sales, largest):
    fig = go.Figure(go.Bar(x=sales, y=[f"Store {s}" for s in sales.index], orientation="h",
                           marker=dict(color=FORECAST_COLOR, cornerradius=4), width=0.6,
                           text=[money(v) for v in sales], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: $%{x:,.0f}<extra></extra>"))
    fig.update_layout(height=240, margin=dict(l=0, r=0, t=10, b=0))
    fig.update_xaxes(visible=False, range=[0, largest * 1.2])     # same scale on both charts
    fig.update_yaxes(autorange="reversed")
    return fig


# ---------- page ----------

history, weekly, past_monthly, monthly, scores, validation = load_data()
stores = sorted(history.Store.unique().tolist())
last_week = history.Date.max()

st.title("Retail sales forecast")
st.caption("Walmart weekly sales of 45 stores, with a 3-year forecast from the LightGBM model "
           "(November 2022 to October 2025).")
store = st.selectbox("Store", [ALL] + stores, key="store", width=250,
                     format_func=lambda s: s if s == ALL else f"Store {s}")

overview, forecast_tab, alerts, accuracy = st.tabs(
    ["Overview", "Forecast", "Reorder alerts", "Model accuracy"])

with overview:
    past = total(pick(history, store))
    ahead = total(pick(weekly, store))
    last_year = past.iloc[-52:].sum()

    columns = st.columns(4)
    columns[0].metric("Actual, last 52 weeks", money(last_year), border=True)
    for i in range(3):                                       # 156 weeks = 3 blocks of 52 weeks
        block = ahead.iloc[i * 52:(i + 1) * 52]
        columns[i + 1].metric(f"Forecast, {block.index[0]:%b %Y} to {block.index[-1]:%b %Y}",
                              money(block.sum()), f"{block.sum() / last_year - 1:+.1%} vs last 52 weeks",
                              delta_color="off", border=True)
    st.caption(f"Each box is 52 weeks. All actual sales, {past.index[0]:%b %Y} to "
               f"{past.index[-1]:%b %Y}: {money(past.sum())}.".replace("$", r"\$"))

    first_year = weekly[weekly.Date <= last_week + pd.Timedelta(weeks=52)]
    ranking = first_year.groupby("Store").Sales.sum().sort_values(ascending=False)
    if store == ALL:
        left, right = st.columns(2)
        left.subheader("5 largest stores")
        left.plotly_chart(store_bars(ranking.head(5), ranking.max()), width="stretch", key="top")
        right.subheader("5 smallest stores")
        right.plotly_chart(store_bars(ranking.tail(5), ranking.max()), width="stretch", key="bottom")
        st.caption("Forecast sales for the first 52 weeks. Both charts use the same scale.")
    else:
        st.info(f"Store {store} is number {ranking.index.get_loc(store) + 1} of {len(ranking)} "
                "by forecast sales in the first 52 weeks.")

with forecast_tab:
    view = st.radio("Show by", ["Month", "Week"], horizontal=True, key="view")
    by_month = view == "Month"
    past = total(pick(past_monthly if by_month else history, store))
    ahead = total(pick(monthly if by_month else weekly, store))
    date_format = "%b %Y" if by_month else "%d %b %Y"

    st.plotly_chart(line_chart([("Actual", past, ACTUAL_COLOR), ("Forecast", ahead, FORECAST_COLOR)],
                               date_format), width="stretch", key="forecast_chart")
    if by_month:
        st.caption("October 2022 is not shown because the data does not cover the whole month. "
                   "The forecast by month stops at September 2025 for the same reason.")
    st.info("These future weeks have no actual sales, so the forecast cannot be scored. The model "
            "assumes no growth after October 2022, and later years are less certain. The dates in this "
            "dataset were moved forward 10 years from the original 2010 to 2012 data.")

    table = pd.concat([past.to_frame().assign(Type="Actual"), ahead.to_frame().assign(Type="Forecast")])
    table = table.reset_index()[["Date", "Type", "Sales"]]
    table["Date"] = table.Date.dt.strftime("%Y-%m" if by_month else "%Y-%m-%d")
    with st.expander("Show the numbers"):
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"Sales": st.column_config.NumberColumn("Sales ($)", format="localized")})
    name = "all_stores" if store == ALL else f"store_{store}"
    st.download_button("Download CSV", table.round(2).to_csv(index=False),
                       f"sales_{name}_{view.lower()}.csv", "text/csv")

with alerts:
    st.warning("The dataset has no stock levels. The stock values below are examples, so type in your "
               "own. Stock is measured in dollars of sales, not in number of items.")

    columns = st.columns(4)
    delivery = columns[0].number_input("Delivery time (weeks)", 1, 12, 2, key="delivery")
    safety = columns[1].number_input("Safety stock (weeks)", 0, 12, 1, key="safety")
    cover = delivery + safety
    dates = [last_week] + sorted(weekly.Date.unique())
    as_of = columns[2].selectbox("Stock counted at the end of week", dates[:len(dates) - cover],
                                 format_func=lambda d: f"{d:%d %b %Y}", key="as_of")
    change = columns[3].slider("Demand change (%)", -50, 50, 0, 5, key="change",
                               help="Your own what-if. The dataset has no promotions, so the model "
                                    "cannot predict the effect of one.")

    average = pick(history, store).groupby("Store").Sales.mean()
    example = (average * EXAMPLE_STOCK_WEEKS).round(-3).rename("Stock").reset_index()

    left, right = st.columns([1, 2])
    left.subheader("1. Type the stock")
    stock = left.data_editor(example, hide_index=True, disabled=["Store"], width="stretch",
                             key=f"stock_{store}", column_config={
                                 "Stock": st.column_config.NumberColumn("Stock ($)", min_value=0, required=True,
                                                                        format="localized")})

    window = weekly[(weekly.Date > as_of) & (weekly.Date <= as_of + pd.Timedelta(weeks=cover))]
    need = window.groupby("Store").Sales.sum() * (1 + change / 100)
    result = stock.assign(Reorder_point=stock.Store.map(need))
    result["Short"] = (result.Reorder_point - result.Stock).clip(lower=0)
    result["Status"] = (result.Stock < result.Reorder_point).map({True: "🔴 Reorder now", False: "🟢 OK"})
    result = result.sort_values("Short", ascending=False)

    right.subheader("2. See which stores must reorder")
    right.markdown(f"**{(result.Short > 0).sum()} of {len(result)}** stores need to reorder")
    number = lambda label: st.column_config.NumberColumn(label, format="localized")
    right.dataframe(result[["Store", "Status", "Stock", "Reorder_point", "Short"]].round(0),
                    hide_index=True, width="stretch",
                    column_config={"Stock": number("Stock ($)"), "Reorder_point": number("Reorder point ($)"),
                                   "Short": number("Short by ($)")})
    st.caption(f"Reorder point = forecast sales for the next {cover} weeks "
               f"({delivery} delivery + {safety} safety), after the demand change. "
               "A store must reorder when its stock is below this point.")

with accuracy:
    st.subheader("Scores of the models, all stores")
    st.dataframe(scores.sort_values("RMSE").round({"MAE": 0, "RMSE": 0}), hide_index=True, width="stretch", column_config={
        "MAE": st.column_config.NumberColumn("MAE ($)", format="localized"),
        "RMSE": st.column_config.NumberColumn("RMSE ($)", format="localized"),
        "R2": st.column_config.NumberColumn("R²", format="%.3f")})
    best = scores.loc[scores.RMSE.idxmin()]
    share = best.MAE / validation.Weekly_Sales.mean()
    st.caption(f"Best model: {best.Model}. On average it is wrong by \\${best.MAE:,.0f} per store per week, "
               f"about {share:.1%} of average weekly sales. Lower MAE and RMSE are better. R² is best at 1.")

    st.subheader("Actual and predicted sales in the test year")
    checked = pick(validation, store)
    st.plotly_chart(line_chart([("Actual", total(checked, "Weekly_Sales"), ACTUAL_COLOR),
                                ("Predicted", total(checked, "LGBM2"), FORECAST_COLOR)], "%d %b %Y"),
                    width="stretch", key="accuracy_chart")
    st.caption("November 2021 to October 2022. The model was trained only on the weeks before this year, "
               "but its settings were chosen on it, so the scores may be slightly too good.")
