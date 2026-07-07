"""
Sales Forecasting — Streamlit Dashboard
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Sales Forecasting Dashboard", page_icon="📊", layout="wide")

# ── Load data ────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('train.csv')
    df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], dayfirst=True)
    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    df['Quarter'] = df['Order Date'].dt.quarter
    return df

df = load_data()

# ── Sidebar navigation ──────────────────────────────────────────────────────
page = st.sidebar.radio("Navigate", [
    "📈 Sales Overview",
    "🔮 Forecast Explorer",
    "🚨 Anomaly Report",
    "📦 Product Demand Segments"
])

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 1: Sales Overview
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📈 Sales Overview":
    st.title("📈 Sales Overview Dashboard")
    st.markdown("Explore overall sales trends across years, months, regions, and categories.")

    # Filters
    col1, col2 = st.columns(2)
    with col1:
        selected_regions = st.multiselect("Filter by Region", df['Region'].unique(), default=df['Region'].unique())
    with col2:
        selected_categories = st.multiselect("Filter by Category", df['Category'].unique(), default=df['Category'].unique())

    filtered = df[(df['Region'].isin(selected_regions)) & (df['Category'].isin(selected_categories))]

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Sales", f"${filtered['Sales'].sum():,.0f}")
    c2.metric("Total Orders", f"{filtered['Order ID'].nunique():,}")
    c3.metric("Avg Order Value", f"${filtered['Sales'].mean():,.2f}")
    c4.metric("Unique Products", f"{filtered['Product ID'].nunique():,}")

    st.divider()

    # Yearly sales bar chart
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Total Sales by Year")
        yearly = filtered.groupby('Year')['Sales'].sum().reset_index()
        fig = px.bar(yearly, x='Year', y='Sales', color_discrete_sequence=['#3498db'],
                     text_auto='$,.0f')
        fig.update_layout(yaxis_title="Total Sales ($)", xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Sales by Category")
        cat_sales = filtered.groupby('Category')['Sales'].sum().reset_index()
        fig = px.pie(cat_sales, values='Sales', names='Category',
                     color_discrete_sequence=['#e74c3c', '#3498db', '#2ecc71'])
        st.plotly_chart(fig, use_container_width=True)

    # Monthly trend
    st.subheader("Monthly Sales Trend")
    monthly = filtered.set_index('Order Date').resample('MS')['Sales'].sum().reset_index()
    monthly.columns = ['Date', 'Sales']
    fig = px.line(monthly, x='Date', y='Sales', markers=True)
    fig.update_traces(line_color='#2c3e50')
    fig.update_layout(yaxis_title="Sales ($)", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    # Region breakdown
    st.subheader("Sales by Region")
    region_year = filtered.groupby(['Year', 'Region'])['Sales'].sum().reset_index()
    fig = px.bar(region_year, x='Year', y='Sales', color='Region', barmode='group',
                 color_discrete_sequence=['#e74c3c', '#3498db', '#2ecc71', '#f39c12'])
    fig.update_layout(yaxis_title="Sales ($)")
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 2: Forecast Explorer
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Forecast Explorer":
    st.title("🔮 Forecast Explorer")
    st.markdown("Select a segment and horizon to see forecasted sales using Prophet.")

    col1, col2 = st.columns(2)
    with col1:
        segment_type = st.selectbox("Segment Type", ["Overall", "Category", "Region"])
    with col2:
        horizon = st.slider("Forecast Horizon (months)", 1, 3, 3)

    if segment_type == "Category":
        segment_value = st.selectbox("Select Category", df['Category'].unique())
        data_subset = df[df['Category'] == segment_value]
    elif segment_type == "Region":
        segment_value = st.selectbox("Select Region", df['Region'].unique())
        data_subset = df[df['Region'] == segment_value]
    else:
        segment_value = "Overall"
        data_subset = df

    monthly = data_subset.set_index('Order Date').resample('MS')['Sales'].sum().reset_index()
    monthly.columns = ['Date', 'Sales']

    # Use Prophet for forecasting
    try:
        from prophet import Prophet

        prophet_data = monthly.rename(columns={'Date': 'ds', 'Sales': 'y'})

        # Train/test split for metrics
        train = prophet_data.iloc[:-3]
        test_actual = prophet_data.iloc[-3:]

        model = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                        daily_seasonality=False, seasonality_mode='multiplicative')
        model.fit(prophet_data)

        future = model.make_future_dataframe(periods=horizon, freq='MS')
        forecast = model.predict(future)

        # Also get test metrics
        model_eval = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                             daily_seasonality=False, seasonality_mode='multiplicative')
        model_eval.fit(train)
        test_pred = model_eval.predict(pd.DataFrame({'ds': test_actual['ds']}))

        mae = mean_absolute_error(test_actual['y'], test_pred['yhat'])
        rmse = np.sqrt(mean_squared_error(test_actual['y'], test_pred['yhat']))

        # Plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=monthly['Date'], y=monthly['Sales'],
                                 mode='lines+markers', name='Actual', line=dict(color='#2c3e50')))

        future_mask = forecast['ds'] > monthly['Date'].max()
        fig.add_trace(go.Scatter(x=forecast.loc[future_mask, 'ds'],
                                 y=forecast.loc[future_mask, 'yhat'],
                                 mode='lines+markers', name='Forecast',
                                 line=dict(color='#e74c3c', width=3)))
        fig.add_trace(go.Scatter(x=forecast.loc[future_mask, 'ds'],
                                 y=forecast.loc[future_mask, 'yhat_upper'],
                                 mode='lines', name='Upper CI',
                                 line=dict(color='#e74c3c', width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=forecast.loc[future_mask, 'ds'],
                                 y=forecast.loc[future_mask, 'yhat_lower'],
                                 mode='lines', name='95% CI', fill='tonexty',
                                 line=dict(color='#e74c3c', width=0),
                                 fillcolor='rgba(231,76,60,0.15)'))

        fig.update_layout(title=f"Prophet Forecast — {segment_value}",
                          yaxis_title="Sales ($)", xaxis_title="", height=500)
        st.plotly_chart(fig, use_container_width=True)

        # Metrics
        col1, col2 = st.columns(2)
        col1.metric("MAE (test set)", f"${mae:,.2f}")
        col2.metric("RMSE (test set)", f"${rmse:,.2f}")

        # Forecast table
        st.subheader("Forecast Values")
        forecast_display = forecast.loc[future_mask, ['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
        forecast_display.columns = ['Date', 'Forecast', 'Lower Bound', 'Upper Bound']
        forecast_display['Date'] = forecast_display['Date'].dt.strftime('%Y-%m')
        for c in ['Forecast', 'Lower Bound', 'Upper Bound']:
            forecast_display[c] = forecast_display[c].apply(lambda x: f"${x:,.2f}")
        st.table(forecast_display.reset_index(drop=True))

    except ImportError:
        st.error("Prophet is not installed. Run `pip install prophet` to enable forecasting.")
        st.info("Showing historical trend only.")
        fig = px.line(monthly, x='Date', y='Sales', markers=True)
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 3: Anomaly Report
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🚨 Anomaly Report":
    st.title("🚨 Anomaly Detection Report")
    st.markdown("Weeks with unusual sales patterns detected using Isolation Forest and Z-Score methods.")

    # Weekly data
    weekly = df.set_index('Order Date').resample('W-MON')['Sales'].sum().reset_index()
    weekly.columns = ['Date', 'Sales']
    weekly = weekly.set_index('Date')
    weekly['Rolling_Mean'] = weekly['Sales'].rolling(window=4, min_periods=1).mean()
    weekly['Rolling_Std'] = weekly['Sales'].rolling(window=4, min_periods=1).std().fillna(0)

    method = st.selectbox("Detection Method", ["Isolation Forest", "Z-Score", "Both"])

    # Isolation Forest
    iso = IsolationForest(contamination=0.08, random_state=42, n_estimators=100)
    weekly['IF_Anomaly'] = iso.fit_predict(weekly[['Sales', 'Rolling_Mean', 'Rolling_Std']].values)

    # Z-Score
    rm = weekly['Sales'].rolling(window=8, center=True, min_periods=1).mean()
    rs = weekly['Sales'].rolling(window=8, center=True, min_periods=1).std().fillna(1)
    weekly['Z_Score'] = (weekly['Sales'] - rm) / rs
    weekly['ZScore_Anomaly'] = (weekly['Z_Score'].abs() > 2).astype(int)

    # Plot
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=weekly.index, y=weekly['Sales'],
                             mode='lines', name='Weekly Sales', line=dict(color='#2c3e50', width=1)))

    if method in ["Isolation Forest", "Both"]:
        if_anom = weekly[weekly['IF_Anomaly'] == -1]
        fig.add_trace(go.Scatter(x=if_anom.index, y=if_anom['Sales'],
                                 mode='markers', name='Isolation Forest',
                                 marker=dict(color='#e74c3c', size=10, symbol='x')))

    if method in ["Z-Score", "Both"]:
        z_anom = weekly[weekly['ZScore_Anomaly'] == 1]
        fig.add_trace(go.Scatter(x=z_anom.index, y=z_anom['Sales'],
                                 mode='markers', name='Z-Score',
                                 marker=dict(color='#f39c12', size=10, symbol='diamond')))

    fig.update_layout(title="Anomaly Detection — Weekly Sales", yaxis_title="Sales ($)", height=500)
    st.plotly_chart(fig, use_container_width=True)

    # Anomaly table
    st.subheader("Detected Anomalies")
    if method == "Isolation Forest":
        anom_df = weekly[weekly['IF_Anomaly'] == -1][['Sales']].copy()
    elif method == "Z-Score":
        anom_df = weekly[weekly['ZScore_Anomaly'] == 1][['Sales']].copy()
    else:
        anom_df = weekly[(weekly['IF_Anomaly'] == -1) | (weekly['ZScore_Anomaly'] == 1)][['Sales']].copy()

    anom_df = anom_df.reset_index()
    anom_df['Date'] = anom_df['Date'].dt.strftime('%Y-%m-%d')
    anom_df['Sales'] = anom_df['Sales'].apply(lambda x: f"${x:,.2f}")
    st.dataframe(anom_df, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 4: Product Demand Segments
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📦 Product Demand Segments":
    st.title("📦 Product Demand Segments")
    st.markdown("Sub-categories clustered by demand characteristics using K-Means.")

    # Build features
    subcat = df.groupby('Sub-Category').agg(
        Total_Sales=('Sales', 'sum'),
        Avg_Order_Value=('Sales', 'mean'),
        Order_Count=('Sales', 'count')
    ).reset_index()

    monthly_sub = df.groupby([pd.Grouper(key='Order Date', freq='MS'), 'Sub-Category'])['Sales'].sum().reset_index()
    vol = monthly_sub.groupby('Sub-Category')['Sales'].std().reset_index()
    vol.columns = ['Sub-Category', 'Volatility']

    yearly_sub = df.groupby(['Year', 'Sub-Category'])['Sales'].sum().reset_index()
    yp = yearly_sub.pivot(index='Sub-Category', columns='Year', values='Sales').fillna(0)
    years = sorted(yp.columns)
    yp['Growth'] = ((yp[years[-1]] - yp[years[0]]) / yp[years[0]].replace(0, 1)) * 100
    growth = yp[['Growth']].reset_index()

    subcat = subcat.merge(vol, on='Sub-Category').merge(growth, on='Sub-Category')

    feat_cols = ['Total_Sales', 'Avg_Order_Value', 'Volatility', 'Growth']
    scaler = StandardScaler()
    X_s = scaler.fit_transform(subcat[feat_cols])

    n_clusters = st.slider("Number of Clusters", 2, 6, 4)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    subcat['Cluster'] = km.fit_predict(X_s)

    labels = {0: 'High Volume, Stable', 1: 'Growing Demand',
              2: 'Low Volume, Volatile', 3: 'Declining Demand',
              4: 'Emerging', 5: 'Niche'}
    subcat['Segment'] = subcat['Cluster'].map(lambda x: labels.get(x, f'Cluster {x}'))

    # PCA scatter
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_s)
    subcat['PC1'] = X_pca[:, 0]
    subcat['PC2'] = X_pca[:, 1]

    fig = px.scatter(subcat, x='PC1', y='PC2', color='Segment', text='Sub-Category',
                     color_discrete_sequence=px.colors.qualitative.Set2,
                     title="Product Demand Clusters (PCA Projection)")
    fig.update_traces(textposition='top center', marker=dict(size=12, line=dict(width=1, color='black')))
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

    # Table
    st.subheader("Sub-Category Assignments")
    display = subcat[['Sub-Category', 'Segment', 'Total_Sales', 'Growth', 'Volatility']].sort_values('Segment')
    display['Total_Sales'] = display['Total_Sales'].apply(lambda x: f"${x:,.2f}")
    display['Growth'] = display['Growth'].apply(lambda x: f"{x:.1f}%")
    display['Volatility'] = display['Volatility'].apply(lambda x: f"${x:,.2f}")
    st.dataframe(display.reset_index(drop=True), use_container_width=True)

    # Strategy recommendations
    st.subheader("Recommended Stocking Strategy")
    strategies = {
        'High Volume, Stable': '✅ Maintain consistent stock. Low risk — use safety stock for minor fluctuations.',
        'Growing Demand': '📈 Gradually increase inventory. Monitor monthly and adjust reorder points up.',
        'Low Volume, Volatile': '⚠️ Minimal base stock + flexible reorder. Consider just-in-time ordering.',
        'Declining Demand': '📉 Reduce inventory gradually. Run clearance. Consider discontinuing weakest items.',
        'Emerging': '🌱 Small initial stock. Watch closely for sustained demand before scaling up.',
        'Niche': '🎯 Specialized stock for targeted customer segments. Low volume but important.'
    }
    for seg in subcat['Segment'].unique():
        st.markdown(f"**{seg}:** {strategies.get(seg, 'Monitor and assess.')}")
