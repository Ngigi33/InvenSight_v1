
"""
Inventory Consumption Analyzer + Forecasting + Budgeting + DB storage
Requirements:
    pip install streamlit pandas scikit-learn openpyxl prophet sqlalchemy matplotlib statsmodels altair
    (prophet is optional; the app falls back to ExponentialSmoothing if prophet isn't installed)
Usage:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import io
import os
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

new_original_df = None
new_current_df = None

# Forecasting libs - try Prophet, otherwise use ExponentialSmoothing
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

DB_PATH = "inventory_history.db"

# ------------------ Helpers ------------------
def init_db(conn):
    cur = conn.cursor()
    # table for snapshots (raw merged consumption per upload)
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS consumption_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            snapshot_date TEXT,
            item_number TEXT,
            description TEXT,
            part_number TEXT,
            location TEXT,
            lot_no TEXT,
            um TEXT,
            original_qty REAL,
            current_qty REAL,
            unit_cost REAL,
            total_cost REAL,
            purpose TEXT,
            frequency_of_use TEXT,
            remark TEXT,
            consumption_week REAL
        )
        """
    )
    conn.commit()

def clean_currency(col_series):
    # remove currency symbols and thousands separators; convert to float
    if col_series.dtype == object:
        return (
            col_series.astype(str)
            .str.replace(r"[^\d\.\-]", "", regex=True)
            .replace("", np.nan)
            .astype(float)
        )
    return col_series

def safe_rename_cols(df):
    # common column variations - adjust to your sheet
    rename_map = {}
    # unify lower/upper variants
    for c in df.columns:
        lc = c.strip().lower()
        if lc in ("on hand", "on_hand", "onhand", "on hand "):
            rename_map[c] = "original_qty"  # used for original file
        if lc in ("on_hand_current", "current_on_hand", "current_qty", "current qty", "current_qty "):
            rename_map[c] = "current_qty"
        if lc in ("item number", "item_number", "item no", "item_no"):
            rename_map[c] = "item_number"
        if lc in ("part number", "part_number", "part_no"):
            rename_map[c] = "part_number"
        if lc in ("lot no.", "lot_no.", "lot no", "lot_no", "lot"):
            rename_map[c] = "lot_no"
        if lc in ("unit cost", "unit_cost", "unitcost", "unit cost "):
            rename_map[c] = "unit_cost"
        if lc in ("total cost", "total_cost", "totalcost"):
            rename_map[c] = "total_cost"
        if lc in ("description", "desc"):
            rename_map[c] = "description"
        if lc in ("location",):
            rename_map[c] = "location"
        if lc in ("um", "u/m"):
            rename_map[c] = "um"
        if lc in ("purpose",):
            rename_map[c] = "purpose"
        if lc in ("frequency_of_use", "frequency of use", "frequency"):
            rename_map[c] = "frequency_of_use"
        if lc in ("remark", "remarks"):
            rename_map[c] = "remark"
    if rename_map:
        df = df.rename(columns=rename_map)
    return df

def prepare_and_merge(original_df, current_df):
    # Normalize names
    original_df = safe_rename_cols(original_df)
    current_df = safe_rename_cols(current_df)

    # Ensure item_number exists
    if "item_number" not in original_df.columns:
        st.error("Original file is missing 'item_number' column (or variant).")
        return None
    if "item_number" not in current_df.columns:
        st.error("Current file is missing 'item_number' column (or variant).")
        return None

    # If original on_hand present rename to original_qty
    if "original_qty" not in original_df.columns and "on_hand" in original_df.columns:
        original_df = original_df.rename(columns={"on_hand": "original_qty"})
    if "current_qty" not in current_df.columns and "on_hand" in current_df.columns:
        # If current file used same header 'on_hand', assume it's current
        current_df = current_df.rename(columns={"on_hand": "current_qty"})

    # If original qty still not present try 'on_hand' column name variations
    if "original_qty" not in original_df.columns:
        possible = [c for c in original_df.columns if "on" in c.lower() and "hand" in c.lower()]
        if possible:
            original_df = original_df.rename(columns={possible[0]: "original_qty"})

    # Convert currency-like columns
    for col in ["unit_cost", "total_cost"]:
        if col in original_df.columns:
            original_df[col] = clean_currency(original_df[col])
        if col in current_df.columns:
            current_df[col] = clean_currency(current_df[col])

    # Convert original_qty/current_qty to numeric if present
    if "original_qty" in original_df.columns:
        original_df["original_qty"] = pd.to_numeric(original_df["original_qty"], errors="coerce").fillna(0)
    if "current_qty" in current_df.columns:
        current_df["current_qty"] = pd.to_numeric(current_df["current_qty"], errors="coerce").fillna(0)

    # Merge - prepare deduplicated frames first, then pick columns to merge
    # (compute cols_to_use after any renames so we don't miss renamed cols).
    # new_original_df = original_df.drop_duplicates(subset=["item_number"])
    # new_current_df = current_df.drop_duplicates(subset=["item_number"])

    # Build grouping columns dynamically (include description only if present)
    grp_cols_orig = ["item_number", "description"] if "description" in original_df.columns else ["item_number"]
    grp_cols_cur = ["item_number", "description"] if "description" in current_df.columns else ["item_number"]

    # Determine which quantity column exists for original/current data
    orig_qty_col = "original_qty" if "original_qty" in original_df.columns else None
    if orig_qty_col is None:
        possible = [c for c in original_df.columns if "on" in c.lower() and "hand" in c.lower()]
        orig_qty_col = possible[0] if possible else None
    if orig_qty_col is None:
        # ensure column exists to avoid later errors
        original_df["original_qty"] = 0
        orig_qty_col = "original_qty"

    cur_qty_col = "current_qty" if "current_qty" in current_df.columns else None
    if cur_qty_col is None:
        # check for ambiguous names or mis-labeled original_qty in current sheet
        if "original_qty" in current_df.columns:
            cur_qty_col = "original_qty"
        else:
            possible_cur = [c for c in current_df.columns if "on" in c.lower() and "hand" in c.lower()]
            cur_qty_col = possible_cur[0] if possible_cur else None
    if cur_qty_col is None:
        # create a zero column so aggregation succeeds
        current_df["current_qty"] = 0
        cur_qty_col = "current_qty"

    # Aggregate using the detected quantity columns. Preserve unit_cost/total_cost
    # by aggregating (mean) so we don't lose pricing information needed later.
    orig_agg = {orig_qty_col: 'sum'}
    if 'unit_cost' in original_df.columns:
        orig_agg['unit_cost'] = 'mean'
    if 'total_cost' in original_df.columns:
        orig_agg['total_cost'] = 'sum'

    new_original_df = original_df.groupby(grp_cols_orig, as_index=False).agg(orig_agg)
    # normalize column name to original_qty
    if orig_qty_col != "original_qty":
        new_original_df = new_original_df.rename(columns={orig_qty_col: "original_qty"})

    cur_agg = {cur_qty_col: 'sum'}
    if 'unit_cost' in current_df.columns:
        cur_agg['unit_cost'] = 'mean'
    if 'total_cost' in current_df.columns:
        cur_agg['total_cost'] = 'sum'

    new_current_df = current_df.groupby(grp_cols_cur, as_index=False).agg(cur_agg)
    # normalize column name to current_qty
    if cur_qty_col != "current_qty":
        new_current_df = new_current_df.rename(columns={cur_qty_col: "current_qty"})

    # Now determine which columns to use for the merge.
    cols_to_use = [c for c in ("item_number", "current_qty") if c in new_current_df.columns]
    if "item_number" not in new_current_df.columns:
        st.error("Current file is missing 'item_number' column (or variant).")
        return None

    st.subheader("Processed & Merged Data")
    st.write("Original (Processed)")
    st.dataframe(new_original_df)
    st.write("Current (Processed)")
    st.dataframe(new_current_df)

    merged = new_original_df.merge(
        new_current_df[cols_to_use],
        on="item_number",
        how="left",
        suffixes=("", "_cur")
    )

    # Ensure current_qty exists after merge; if not present create and fill with 0
    if "current_qty" not in merged.columns:
        merged["current_qty"] = 0
    else:
        merged["current_qty"] = merged["current_qty"].fillna(0)

    # Compute consumption
    if "original_qty" not in merged.columns:
        # If original_qty not present, attempt to use 'on_hand' as original
        if "on_hand" in merged.columns:
            merged = merged.rename(columns={"on_hand": "original_qty"})
            merged["original_qty"] = pd.to_numeric(merged["original_qty"], errors="coerce").fillna(0)
        else:
            st.error("Original quantities not found. Make sure original file has an 'on_hand' or 'original_qty' column.")
            return None

    merged["consumption_week"] = merged["original_qty"] - merged["current_qty"]
    merged["consumption_week"] = merged["consumption_week"].fillna(0)

    # If unit_cost is present in either original or current aggregated frames,
    # prefer the original file's `unit_cost` and fall back to current's.
    if 'unit_cost_cur' in merged.columns and 'unit_cost' not in merged.columns:
        merged = merged.rename(columns={'unit_cost_cur': 'unit_cost'})
    elif 'unit_cost' in merged.columns and 'unit_cost_cur' in merged.columns:
        merged['unit_cost'] = merged['unit_cost'].fillna(merged['unit_cost_cur'])
        merged = merged.drop(columns=['unit_cost_cur'])

    return merged

def save_snapshot_to_db(conn, merged_df, snapshot_date):
    cur = conn.cursor()
    for _, row in merged_df.iterrows():
        cur.execute(
            """
            INSERT INTO consumption_snapshots (
                snapshot_date, item_number, description, part_number, location, lot_no, um,
                original_qty, current_qty, unit_cost, total_cost, purpose, frequency_of_use,
                remark, consumption_week
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                snapshot_date,
                row.get("item_number"),
                row.get("description"),
                row.get("part_number"),
                row.get("location"),
                row.get("lot_no"),
                row.get("um"),
                float(row.get("original_qty") or 0),
                float(row.get("current_qty") or 0),
                float(row.get("unit_cost") or 0),
                float(row.get("total_cost") or 0),
                row.get("purpose"),
                row.get("frequency_of_use"),
                row.get("remark"),
                float(row.get("consumption_week") or 0)
            )
        )
    conn.commit()

def get_history_for_item(conn, item_number):
    df = pd.read_sql_query(
        "SELECT snapshot_date, consumption_week FROM consumption_snapshots WHERE item_number = ? ORDER BY snapshot_date",
        conn,
        params=(item_number,)
    )
    if df.empty:
        return None
    df['snapshot_date'] = pd.to_datetime(df['snapshot_date'])
    df = df.rename(columns={'snapshot_date':'ds', 'consumption_week':'y'})
    return df

def forecast_series(df_history, periods_weeks=4):
    # df_history: dataframe with ds (datetime) and y (numeric)
    if PROPHET_AVAILABLE:
        m = Prophet(weekly_seasonality=True, daily_seasonality=False, yearly_seasonality=False)
        m.fit(df_history)
        future = m.make_future_dataframe(periods=periods_weeks, freq='W')
        fcst = m.predict(future)
        # return only the forecasted period
        fcst_period = fcst[fcst['ds'] > df_history['ds'].max()]
        total_forecast = fcst_period['yhat'].sum()
        return fcst, total_forecast
    else:
        # fallback: use ExponentialSmoothing on index-based series
        s = df_history.set_index('ds').resample('W').mean().fillna(0)['y']
        if len(s) < 2:
            # not enough history; fallback to last value * periods
            last = s.iloc[-1] if len(s) > 0 else 0
            return None, float(last * periods_weeks)
        model = ExponentialSmoothing(s, trend=None, seasonal=None)
        fit = model.fit(optimized=True)
        pred = fit.forecast(periods_weeks)
        total_forecast = pred.sum()
        # build dataframe similar to prophet output for plotting
        future_dates = pred.index
        fcst_df = pd.DataFrame({'ds': future_dates, 'yhat': pred.values})
        return fcst_df, float(total_forecast)

# ------------------ Streamlit UI ------------------
st.set_page_config(layout="wide", page_title="Inventory Analyzer & Forecaster")
st.title("Inventory Analyzer — Consumption, Forecasting & Budgeting")

st.markdown(
    """
Upload two Excel files:
- ORIGINAL inventory (start of period)
- CURRENT inventory (after withdrawal)
The app will compute weekly consumption (original - current), save the snapshot to a local SQLite DB,
and allow forecasting + budgeting based on accumulated history.
"""
)

# Initialize DB
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
init_db(conn)

# File upload widgets
col1, col2 = st.columns(2)
with col1:
    original_file = st.file_uploader("Upload ORIGINAL Inventory (before usage)", type=["xlsx", "xls"], key="orig")
with col2:
    current_file = st.file_uploader("Upload CURRENT Inventory (after usage)", type=["xlsx", "xls"], key="cur")

if original_file and current_file:
    try:
        original_df = pd.read_excel(original_file,skiprows=1)
        current_df = pd.read_excel(current_file,skiprows=[1])
        last_col=current_df.columns[-1]
        
    except Exception as e:
        st.error(f"Error reading Excel files: {e}")
        st.stop()

    current_df = current_df.rename(columns={'on_hand': 'current_qty'})

    st.subheader("File previews")
    st.write("Original (first 5 rows)")
    st.dataframe(original_df.head())
    st.write("Current (first 5 rows)")
    st.dataframe(current_df.head())



    merged = prepare_and_merge(original_df.copy(), current_df.copy())
    if merged is None:
        st.stop()
    

    st.subheader("Computed consumption (merged)")
    st.dataframe(merged)

    # Allow user to set snapshot date (default today)
    snapshot_date = st.date_input("Snapshot date for this upload", value=datetime.utcnow().date())
    save_click = st.button("Save this snapshot to history DB")
    if save_click:
        save_snapshot_to_db(conn, merged, snapshot_date.isoformat())
        st.success("Snapshot saved to DB.")

    # Quick summary
    st.markdown("### Quick summary")
    total_consumed = merged['consumption_week'].sum()
    avg_consumed = merged['consumption_week'].mean()
    st.write(f"Total units consumed (this snapshot): **{total_consumed:.2f}**")
    st.write(f"Average consumption per SKU (this snapshot): **{avg_consumed:.2f}**")

    # Basic high-consumption label
    threshold_method = st.selectbox("Threshold method for 'high consumption' label", options=["Top 20% quantile", "Mean", "Absolute threshold"])
    if threshold_method == "Top 20% quantile":
        threshold = merged['consumption_week'].quantile(0.80)
    elif threshold_method == "Mean":
        threshold = merged['consumption_week'].mean()
    else:
        abs_t = st.number_input("Absolute threshold (units/week)", value=5.0)
        threshold = abs_t

    merged['high_consumption_simple'] = (merged['consumption_week'] > threshold).astype(int)
    st.write(f"Using threshold = {threshold:.3f}")
    st.dataframe(merged[['item_number', 'description', 'original_qty', 'current_qty', 'consumption_week', 'high_consumption_simple']])

    # ------------------ ML optional: train on this snapshot (not ideal but available)
    st.markdown("### Optional: Train a small ML model on current snapshot (toy demo)")
    if st.checkbox("Train RandomForest on this snapshot (features: numeric columns)"):
        # Start with numeric columns but avoid excluding potentially useful
        # quantity columns by default. We always exclude targets/leaky cols.
        excluded = ['high_consumption_simple', 'consumption_week']
        numeric_cols = merged.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in numeric_cols if c not in excluded]

        # If no numeric features found, build a few simple, safe derived features
        # from available columns (differences, percentages, cost availability).
        if len(feature_cols) == 0:
            # create orig_cur_diff and pct_consumed where possible
            if 'original_qty' in merged.columns and 'current_qty' in merged.columns:
                merged['orig_cur_diff'] = merged['original_qty'].fillna(0) - merged['current_qty'].fillna(0)
                merged['pct_consumed'] = merged.apply(
                    lambda r: (r['orig_cur_diff'] / r['original_qty']) if r['original_qty'] and r['original_qty'] != 0 else 0,
                    axis=1
                )
            # unit cost indicators
            if 'unit_cost' in merged.columns:
                merged['unit_cost_filled'] = merged['unit_cost'].fillna(0)
                merged['has_unit_cost'] = (~merged['unit_cost'].isna()).astype(int)
            else:
                merged['unit_cost_filled'] = 0
                merged['has_unit_cost'] = 0

            # recompute numeric columns after adding engineered features
            numeric_cols = merged.select_dtypes(include=[np.number]).columns.tolist()
            feature_cols = [c for c in numeric_cols if c not in excluded]

        if len(feature_cols) == 0:
            st.warning("No numeric feature columns available for training after engineering. Provide numeric columns or allow automatic feature creation.")
        else:
            X = merged[feature_cols].fillna(0)
            y = merged['high_consumption_simple']
            try:
                model = RandomForestClassifier(random_state=42, n_estimators=100)
                model.fit(X, y)
                merged['ml_predicted_consumption_flag'] = model.predict(X)
                st.write("Trained. Sample predictions:")
                show_cols = ['item_number', 'consumption_week', 'high_consumption_simple', 'ml_predicted_consumption_flag']
                # include a couple of feature columns in the preview
                show_cols += feature_cols[:2]
                st.dataframe(merged[show_cols].head())
            except Exception as e:
                st.error(f"Error training model: {e}")

    # ------------------ Forecasting panel ------------------
    st.markdown("---")
    st.header("Forecasting & Budget Projection")

    # List items (use item_number + description)
    merged['label'] = merged['item_number'].astype(str) + " | " + merged.get('description', '').astype(str)
    item_options = merged['item_number'].astype(str).tolist()
    sel_item = st.selectbox("Select item to forecast", options=item_options)

    periods = st.slider("Forecast horizon (weeks)", min_value=1, max_value=12, value=4)

    # Build history from DB
    hist_df = get_history_for_item(conn, sel_item)
    if hist_df is None or len(hist_df) < 1:
        st.info("No historical snapshots found for this item. Save snapshots first or allow fallback forecasting.")
        # fallback forecast = last consumption * periods
        last_consumption = merged.loc[merged['item_number'] == sel_item, 'consumption_week'].iloc[0]
        fallback_total = float(last_consumption * periods)
        st.write(f"Fallback forecast (last consumption * {periods} weeks): **{fallback_total:.2f} units**")
        forecast_plot_df = pd.DataFrame({'ds': [datetime.utcnow().date() + timedelta(weeks=i+1) for i in range(periods)],
                                         'yhat': [last_consumption for _ in range(periods)]})
        fig, ax = plt.subplots()
        ax.plot(forecast_plot_df['ds'], forecast_plot_df['yhat'], marker='o')
        ax.set_title("Fallback forecast (units per week)")
        ax.set_xlabel("Week")
        ax.set_ylabel("Units")
        st.pyplot(fig)
    else:
        st.write("Historical consumption (from DB):")
        st.dataframe(hist_df.tail(12))
        # Forecast
        with st.spinner("Fitting forecasting model..."):
            fcst_df, total_forecast = forecast_series(hist_df, periods_weeks=periods)
        st.write(f"Forecasted TOTAL consumption over next {periods} weeks: **{total_forecast:.2f} units**")
        # Plot history + forecast (handle fallback when fcst_df is None)
        fig, ax = plt.subplots()
        ax.plot(hist_df['ds'], hist_df['y'], label='history', marker='o')

        if fcst_df is None:
            # Not enough history for the forecasting model; build a fallback
            # forecast series using the last known value repeated for the horizon.
            last_val = hist_df['y'].iloc[-1] if len(hist_df) > 0 else 0
            forecast_plot_df = pd.DataFrame({
                'ds': [hist_df['ds'].max() + timedelta(weeks=i+1) for i in range(periods)],
                'yhat': [last_val for _ in range(periods)]
            })
            ax.plot(forecast_plot_df['ds'], forecast_plot_df['yhat'], label='forecast (fallback)', marker='o')
        else:
            if PROPHET_AVAILABLE:
                # fcst_df is the full prophet frame; plot only the future part
                future_part = fcst_df[fcst_df['ds'] > hist_df['ds'].max()]
                ax.plot(future_part['ds'], future_part['yhat'], label='forecast', marker='o')
            else:
                # fcst_df is already the short future-only dataframe
                ax.plot(fcst_df['ds'], fcst_df['yhat'], label='forecast', marker='o')
        ax.set_title(f"History + Forecast for {sel_item}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Units per week")
        ax.legend()
        st.pyplot(fig)

    # Budget projection for high-consumption items
    st.markdown("### Budget projection for top high-consumption items")
    num_top = st.number_input("Number of top high-consumption SKUs to include", min_value=1, max_value=200, value=10)
    # Build a list of items with history total forecast
    # For scalability we will forecast only top N by historical mean consumption if available, or by this snapshot consumption
    merged['historical_mean'] = 0.0
    cursor = conn.cursor()
    for idx, row in merged.iterrows():
        item = row['item_number']
        hist = get_history_for_item(conn, item)
        if hist is not None and not hist.empty:
            merged.at[idx, 'historical_mean'] = hist['y'].mean()
        else:
            merged.at[idx, 'historical_mean'] = row['consumption_week']

    merged_sorted = merged.sort_values('historical_mean', ascending=False).head(num_top)

    budget_horizon_weeks = st.slider("Budget horizon (weeks)", min_value=1, max_value=12, value=4, key="budget_horizon")

    budget_rows = []
    for _, r in merged_sorted.iterrows():
        item = r['item_number']
        unit_cost = float(r.get('unit_cost') or 0.0)
        # Forecast for this item using history if available
        hist = get_history_for_item(conn, item)
        if hist is None or hist.empty:
            estimated_units = r['consumption_week'] * budget_horizon_weeks
        else:
            _, estimated_units = forecast_series(hist, periods_weeks=budget_horizon_weeks)
        est_cost = estimated_units * unit_cost
        budget_rows.append({
            "item_number": item,
            "description": r.get('description'),
            "estimated_units": round(float(estimated_units), 2),
            "unit_cost": unit_cost,
            "estimated_cost": round(float(est_cost), 2)
        })
    budget_df = pd.DataFrame(budget_rows)
    total_budget = budget_df['estimated_cost'].sum()
    st.write(f"Estimated total budget for next {budget_horizon_weeks} weeks (top {num_top} SKUs): **€ {total_budget:,.2f}**")
    st.dataframe(budget_df)

    # ------------------ Charts for usage trends (aggregated) ------------------
    st.markdown("---")
    st.header("Usage trends (aggregate)")
    # monthly / weekly aggregated over history DB
    hist_all = pd.read_sql_query("SELECT snapshot_date, item_number, consumption_week FROM consumption_snapshots", conn)
    if hist_all.empty:
        st.info("No history in DB yet. Save snapshots to build trends.")
    else:
        hist_all['snapshot_date'] = pd.to_datetime(hist_all['snapshot_date'])
        agg = hist_all.groupby(pd.Grouper(key='snapshot_date', freq='W'))['consumption_week'].sum().reset_index()
        fig, ax = plt.subplots()
        ax.plot(agg['snapshot_date'], agg['consumption_week'], marker='o')
        ax.set_title("Total weekly consumption (all items)")
        ax.set_xlabel("Week")
        ax.set_ylabel("Units consumed (sum)")
        st.pyplot(fig)

    # ------------------ Download Excel (merged + budget) ------------------
    st.markdown("---")
    st.header("Download results")
    # prepare output Excel in memory
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        merged.to_excel(writer, sheet_name="merged_consumption", index=False)
        budget_df.to_excel(writer, sheet_name="budget_estimate", index=False)
        # optionally add historical snapshots
        try:
            hist_all = pd.read_sql_query("SELECT * FROM consumption_snapshots", conn)
            hist_all.to_excel(writer, sheet_name="snapshot_history", index=False)
        except Exception:
            pass
    output.seek(0)
    st.download_button("Download Excel report (merged + budget + history)", data=output, file_name="inventory_analysis.xlsx")

# Show DB status / quick admin
st.sidebar.header("Database")
if st.sidebar.button("Show DB summary"):
    cur = conn.cursor()
    cur.execute("SELECT COUNT(DISTINCT item_number) FROM consumption_snapshots")
    items = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM consumption_snapshots")
    rows = cur.fetchone()[0]
    st.sidebar.write(f"Distinct items in history: {items}")
    st.sidebar.write(f"Total snapshot rows saved: {rows}")

if st.sidebar.button("Clear DB (delete all history)"):
    confirm = st.sidebar.checkbox("I confirm I want to delete all saved history (irreversible)")
    if confirm:
        cur = conn.cursor()
        cur.execute("DELETE FROM consumption_snapshots")
        conn.commit()
        st.sidebar.success("DB cleared.")

st.sidebar.markdown("App created: Inventory Analyzer with forecasting and budgeting.")
