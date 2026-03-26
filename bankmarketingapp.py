import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import lightgbm as lgb
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Strategic AI: Bank Lead Optimizer", layout="wide")

# --- 1. ENHANCED DATA LOADING ---
@st.cache_data
def load_and_model():
    # Ensure this path is correct for your machine
    df = pd.read_csv(r"C:\Users\Admin\Downloads\bank+marketing\bank\bank-full.csv", sep=';')
    df = df.drop(columns=['duration']) # PREVENT LEAKAGE
    df['y'] = df['y'].map({'yes': 1, 'no': 0})
    df_final = pd.get_dummies(df, drop_first=True)
    X = df_final.drop('y', axis=1)
    y = df_final['y']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    model = lgb.LGBMClassifier(is_unbalance=True, random_state=42, verbosity=-1)
    model.fit(X_train, y_train)
    
    # NOW RETURNING THE MODEL OBJECT TOO
    return y_test, model.predict_proba(X_test)[:, 1], X_test, model

# Update: Receiving 4 variables now
y_test, y_probs, X_test, model = load_and_model()

# --- 2. SIDEBAR: STRATEGIC CONTROLS ---
st.sidebar.header("🕹️ Simulation Parameters")

with st.sidebar.expander("Financials", expanded=True):
    cost_call = st.slider("Cost per Call ($)", 5, 50, 10)
    rev_sub = st.slider("Revenue per Sub ($)", 100, 2000, 500)

with st.sidebar.expander("Operational Constraints"):
    num_agents = st.number_input("Number of Call Agents", 1, 500, 50)
    calls_per_day = st.slider("Calls per Agent/Day", 10, 100, 40)
    campaign_days = st.slider("Campaign Duration (Days)", 1, 30, 10)

with st.sidebar.expander("Customer Experience (UX)"):
    brand_damage_cost = st.slider("Cost of 'Annoying' a Non-Buyer ($)", 0, 20, 2)

# --- 3. CALCULATIONS ---
total_capacity = num_agents * calls_per_day * campaign_days

results = pd.DataFrame({'true_y': y_test, 'prob': y_probs})
results = results.sort_values(by='prob', ascending=False).reset_index(drop=True)

results['calls'] = range(1, len(results) + 1)
results['subs'] = results['true_y'].cumsum()

# Advanced Profit Logic
results['gross_revenue'] = results['subs'] * rev_sub
results['operational_cost'] = results['calls'] * cost_call
results['annoyance_penalty'] = (results['calls'] - results['subs']) * brand_damage_cost
results['net_profit'] = results['gross_revenue'] - results['operational_cost'] - results['annoyance_penalty']

# --- 3.5 ADD THESE LINES HERE ---
max_profit = results['net_profit'].max()
max_profit_calls = results['net_profit'].idxmax() + 1 # +1 because index starts at 0

# --- 4. DASHBOARD ---
st.title("🏦 AI-Driven Marketing: Strategic Decision Support System")
st.info(f"**Operational Reality Check:** Your current staff can only handle **{total_capacity:,}** calls in {campaign_days} days.")

m1, m2, m3, m4 = st.columns(4)
capacity_idx = min(total_capacity, len(results)-1)
stats_at_cap = results.loc[capacity_idx]

m1.metric("Predicted Profit", f"${stats_at_cap['net_profit']:,.0f}")
m2.metric("Conversions Captured", f"{int(stats_at_cap['subs'])}")
m3.metric("Lead Efficiency", f"{(stats_at_cap['subs']/stats_at_cap['calls']*100):.1f}%")
m4.metric("Market Reach", f"{(stats_at_cap['calls']/len(results)*100):.1f}%")

# --- 5. VISUALIZATIONS ---
tab1, tab2, tab3 = st.tabs(["Profit Analysis", "Operational Capacity", "Feature Influence"])

with tab1:
    fig_p = px.line(results, x='calls', y='net_profit', title="Net Profit Curve")
    fig_p.add_vline(x=total_capacity, line_dash="dash", line_color="orange", annotation_text="Staff Capacity Limit")
    st.plotly_chart(fig_p, use_container_width=True)

with tab2:
    results['revenue_pct'] = (results['subs'] / results['true_y'].sum()) * 100
    fig_g = px.area(results, x='calls', y='revenue_pct', title="Revenue Capture Rate")
    fig_g.add_vline(x=total_capacity, line_color="orange")
    st.plotly_chart(fig_g, use_container_width=True)

# Update the tab3 section in your code:
with tab3:
    st.write("### Why did the AI pick these customers?")
    importance = pd.DataFrame({'Feature': X_test.columns, 'Importance': model.feature_importances_})
    
    # Rename for clarity
    importance['Feature'] = importance['Feature'].replace({
        'poutcome_success': 'Previous Campaign Success',
        'housing_yes': 'Has Housing Loan',
        'month_mar': 'Contacted in March',
        'loan_yes': 'Has Personal Loan'
    })
    
    importance = importance.sort_values('Importance', ascending=False).head(10)
    fig_imp = px.bar(importance, x='Importance', y='Feature', orientation='h', 
                     title="Top 10 Drivers of Subscription",
                     color_discrete_sequence=['#2ecc71'])
    st.plotly_chart(fig_imp, use_container_width=True)

# --- 6. DYNAMIC INSIGHTS ---
st.divider()
st.subheader("📌 Strategic Recommendation")

if total_capacity < max_profit_calls:
    st.warning(f"**RESOURCE GAP IDENTIFIED:** Your current staff can only reach {total_capacity:,} leads, but the AI suggests the 'Profit Peak' is at {max_profit_calls:,} calls. You are leaving approximately **${(max_profit - stats_at_cap['net_profit']):,.0f}** in potential profit on the table due to staffing limits.")
else:
    st.success(f"**EFFICIENCY ACHIEVED:** Your staff has enough capacity to reach the 'Profit Peak'. The AI recommends stopping after **{max_profit_calls:,}** calls to avoid high operational costs and customer fatigue.")

