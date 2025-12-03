import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from scipy.stats import norm

st.set_page_config(page_title="MVO Portfolio Optimizer", layout="wide")
plt.style.use('dark_background')
NEON_PALETTE = ['#00FF00', '#FF00FF', '#00FFFF', '#FFFF00', '#FF00AA', '#AA00FF', '#00AAFF']

st.markdown("""
    <style>
    .stApp {background-color: #232428 !important;color: #FFFFFF !important;}
    
    .block-container {
        padding-top: 2.3rem !important;
        padding-bottom: 1rem !important;padding-left: 10px !important;
        padding-right: 10px !important;max-width: 100% !important;
    }
    
    section[data-testid="stSidebar"] {
        width: 20vw !important;min-width: 280px !important;
        background-color: #2b2d31 !important;
        }
    
    section[data-testid="stSidebar"] .block-container {
        padding-top: 0rem !important; padding-left: 0.75rem !important; 
        padding-right: 0.75rem !important; 
        padding-bottom: 1rem !important; 
        gap: 0rem !important;
        }
        
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div {gap: 0.5rem !important;}
    
    section[data-testid="stSidebar"] h1 {
        font-size: 18px !important; 
        font-weight: 700 !important; 
        color: #f2f3f5 !important; 
        margin-bottom: 2px !important; 
        margin-top: -10px !important; 
        padding-bottom: 0px !important; 
        line-height: 1.2 !important;}
        
    section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] .stMarkdown h3 {
        font-size: 13px !important; 
        font-weight: 600 !important; 
        text-transform: uppercase; 
        letter-spacing: 0.5px; color: #b5bac1 !important; 
        margin-top: 16px !important; margin-bottom: 6px !important; 
        padding: 0px !important; 
        line-height: 1.2 !important;}
        
    h5 {
        color: #00FFFF !important; 
        font-weight: 600 !important; 
        letter-spacing: 1px !important;}
        
    section[data-testid="stSidebar"] label {
        font-size: 14px !important; 
        font-weight: 500 !important; 
        color: #dbdee1 !important; 
        margin-bottom: 4px !important; 
        height: auto !important; 
        min-height: auto !important;}
        
    section[data-testid="stSidebar"] input {
        font-size: 14px !important; 
        color: #f2f3f5 !important; 
        padding-left: 8px !important;}
    
    div[data-baseweb="input"] {
        background-color: #1e1f22 !important; 
        border: 1px solid #1e1f22 !important; 
        border-radius: 4px !important; 
        height: 38px !important; 
        min-height: 38px !important;}
        
    div[data-baseweb="input"] input {padding: 8px 0px !important;}
    div[data-baseweb="input"]:focus-within {border: 1px solid #5865F2 !important;}
    .stTextInput, .stNumberInput {margin-bottom: 0px !important;}
   
    div.stButton > button {
        background-color: #5865F2 !important; 
        color: white !important; 
        border: none !important; 
        border-radius: 4px !important; 
        height: 38px !important; min-height: 38px !important; 
        font-size: 14px !important; 
        font-weight: 600 !important; 
        line-height: 38px !important; 
        width: 100% !important; 
        padding: 0px !important;}
        
    div.stButton > button:hover {background-color: #4752c4 !important;}
    
    .created-by-label {
        font-size: 10px !important; 
        font-weight: 700 !important; 
        color: #23a559 !important; 
        margin-bottom: 0px !important; 
        line-height: 1.2 !important;}
    
    .created-by-link {
        display: flex; 
        align-items: center; 
        background-color: #1e1f22; 
        padding: 4px 8px; 
        border-radius: 4px; 
        text-decoration: none; 
        color: #f2f3f5 !important; 
        font-size: 11px; 
        font-weight: 500; 
        margin-bottom: 8px; 
        height: 28px;}
        
    .created-by-link:hover {background-color: #2b2d31; border: 1px solid #5865F2;}
    .linkedin-icon {color: #0077b5; margin-right: 6px; font-weight: bold; font-size: 12px;}
    [data-testid="stSidebar"] [data-testid="stDataFrame"] {font-size: 10px !important;}
    section[data-testid="stSidebar"] hr {margin-top: 10px !important; margin-bottom: 10px !important;}
    
    div[data-testid="stMetric"] {
        background-color: #2b2d31 !important; 
        padding: 10px; 
        border-radius: 8px; 
        border: 1px solid #3f4147; 
        box-shadow: 0 2px 5px rgba(0,0,0,0.3); 
        min-height: 100px;}
    
    div[data-testid="stMetric"] label {color: #b9bbbe !important; 
        font-size: 13px !important; 
        white-space: normal !important; 
        overflow: visible !important; 
        height: auto !important; 
        min-height: 30px !important; 
        line-height: 1.2 !important;}
    
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {color: #00ff00 !important; 
        text-shadow: 0 0 5px rgba(0, 255, 0, 0.3); 
        font-size: 22px !important; font-weight: 700 !important; 
        white-space: nowrap !important; 
        overflow: hidden !important; 
        text-overflow: ellipsis !important;}
    </style>
    """, unsafe_allow_html=True)

if 'portfolio_data' not in st.session_state:
    st.session_state['portfolio_data'] = {}

def add_asset():
    raw_ticker = st.session_state.ticker_input.upper().strip()
    try:
        ret_val = float(st.session_state.return_input)
    except ValueError:
        st.error("Return must be a number.")
        return
    if not raw_ticker:
        st.error("Please enter a ticker symbol.")
        return
    ticker = f"{raw_ticker}.NS" if not raw_ticker.endswith(".NS") else raw_ticker
    st.session_state['portfolio_data'][ticker] = ret_val
    st.success(f"Added {ticker}")

def remove_assets():
    for ticker in st.session_state.assets_to_remove:
        if ticker in st.session_state['portfolio_data']:
            del st.session_state['portfolio_data'][ticker]
    st.success("Selected assets removed.")

def calculate_risk_contribution(weights, cov_matrix):
    port_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
    port_volatility = np.sqrt(port_variance)
    marginal_contrib = np.dot(cov_matrix, weights) / port_volatility
    risk_contrib = weights * marginal_contrib
    risk_contrib_pct = risk_contrib / port_volatility
    return risk_contrib_pct

def run_optimization():
    portfolio_data = st.session_state['portfolio_data']
    if len(portfolio_data) < 2:
        st.error("Please add at least 2 assets to optimize.")
        return
    user_tickers = list(portfolio_data.keys())
    all_tickers = user_tickers + ['^NSEI']
    expected_returns_input = np.array([portfolio_data[t] for t in user_tickers]) / 100.0
    with st.spinner("Fetching market data and optimizing..."):
        try:
            raw_data = yf.download(all_tickers, period="2y", progress=False)
            if raw_data.empty:
                st.error("No data found for tickers.")
                return
            target_col = 'Adj Close'
            if isinstance(raw_data.columns, pd.MultiIndex):
                if 'Adj Close' in raw_data.columns.get_level_values(0):
                    target_col = 'Adj Close'
                elif 'Close' in raw_data.columns.get_level_values(0):
                    target_col = 'Close'
                else:
                    st.error(f"Could not find price data. Columns: {raw_data.columns}")
                    return
                data = raw_data[target_col]
            else:
                if 'Adj Close' in raw_data.columns:
                    target_col = 'Adj Close'
                elif 'Close' in raw_data.columns:
                    target_col = 'Close'
                else:
                    st.error(f"Could not find price data.")
                    return
                data = raw_data[[target_col]]
            data = data.dropna()
            available_tickers = [t for t in user_tickers if t in data.columns]
            has_market_data = '^NSEI' in data.columns
            if len(available_tickers) < 2:
                st.error("Not enough valid asset data to optimize.")
                return
            market_returns = None
            if has_market_data:
                market_returns = data['^NSEI'].pct_change().dropna()
            expected_returns_input = np.array([portfolio_data[t] for t in available_tickers]) / 100.0
            asset_data = data[available_tickers]
            asset_returns = asset_data.pct_change().dropna()
            cov_matrix = asset_returns.cov() * 252
            num_assets = len(available_tickers)
            args = (expected_returns_input, cov_matrix)
            constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
            bounds = tuple((0.0, 1.0) for asset in range(num_assets))
            init_guess = num_assets * [1. / num_assets]
            rf_rate = 0.06
            def negative_sharpe(weights, exp_returns, cov_mat):
                p_ret = np.sum(weights * exp_returns)
                p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_mat, weights)))
                return - ((p_ret - rf_rate) / p_vol)
            result = minimize(negative_sharpe, init_guess, args=args, method='SLSQP', bounds=bounds, constraints=constraints)
            if not result.success:
                st.error("Optimization failed to converge.")
                return
            optimal_weights = result.x
            opt_return = np.sum(optimal_weights * expected_returns_input)
            opt_volatility = np.sqrt(np.dot(optimal_weights.T, np.dot(cov_matrix, optimal_weights)))
            opt_sharpe = (opt_return - rf_rate) / opt_volatility
            hist_port_returns = asset_returns.dot(optimal_weights)
            confidence_level = 0.95
            var_95 = np.percentile(hist_port_returns, (1 - confidence_level) * 100)
            es_95 = hist_port_returns[hist_port_returns <= var_95].mean()
            negative_returns = hist_port_returns[hist_port_returns < 0]
            downside_std = negative_returns.std() * np.sqrt(252)
            sortino_ratio = (opt_return - rf_rate) / downside_std if downside_std > 0 else 0
            beta = np.nan
            treynor_ratio = np.nan
            if market_returns is not None:
                common_index = hist_port_returns.index.intersection(market_returns.index)
                if len(common_index) > 0:
                    p_ret_aligned = hist_port_returns.loc[common_index]
                    m_ret_aligned = market_returns.loc[common_index]
                    covariance = np.cov(p_ret_aligned, m_ret_aligned)[0, 1]
                    market_variance = np.var(m_ret_aligned)
                    if market_variance > 0:
                        beta = covariance / market_variance
                        if abs(beta) > 0.001:
                            treynor_ratio = (opt_return - rf_rate) / beta
            individual_volatilities = np.sqrt(np.diag(cov_matrix))
            weighted_avg_vol = np.sum(optimal_weights * individual_volatilities)
            diversification_ratio = weighted_avg_vol / opt_volatility
            metrics = {
                "Return": opt_return,
                "Volatility": opt_volatility,
                "Sharpe": opt_sharpe,
                "Sortino": sortino_ratio,
                "Beta": beta,
                "Treynor": treynor_ratio,
                "VaR (95%)": var_95,
                "ES (95%)": es_95,
                "Div Ratio": diversification_ratio
            }
            display_dashboard(available_tickers, optimal_weights, cov_matrix, expected_returns_input, asset_returns, metrics, hist_port_returns, market_returns)
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")

def display_dashboard(tickers, weights, cov_matrix, exp_returns, daily_returns, metrics, hist_port_returns, market_returns):
    st.markdown("---")
    plt.rcParams['figure.facecolor'] = 'none'
    plt.rcParams['axes.facecolor'] = 'none'
    plt.rcParams['text.color'] = 'white'
    plt.rcParams['axes.labelcolor'] = 'white'
    plt.rcParams['xtick.color'] = 'white'
    plt.rcParams['ytick.color'] = 'white'
    col1, col2 = st.columns([1, 1.5])
    with col1:
        st.markdown("##### Optimal Allocation")
        fig1, ax1 = plt.subplots(figsize=(6, 6))
        mask = weights > 0.01
        p_weights = weights[mask]
        p_labels = np.array(tickers)[mask]
        wedges, texts, autotexts = ax1.pie(p_weights, labels=p_labels, autopct='%1.1f%%', startangle=140,colors=NEON_PALETTE, wedgeprops=dict(width=0.4, edgecolor='#232428'))
        plt.setp(texts, color='white', fontweight='bold', fontsize=10)
        plt.setp(autotexts, color='white', fontweight='bold', fontsize=12)
        st.pyplot(fig1, use_container_width=True)
    with col2:
        st.markdown("##### Key Metrics")
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        r1c1.metric("Exp. Return", f"{metrics['Return'] * 100:.2f}%")
        r1c2.metric("Volatility", f"{metrics['Volatility'] * 100:.2f}%")
        r1c3.metric("Beta", f"{metrics['Beta']:.2f}" if not np.isnan(metrics['Beta']) else "N/A")
        r1c4.metric("Div. Ratio", f"{metrics['Div Ratio']:.2f}")
        st.markdown("##### Risk-Adjusted Returns")
        r2c1, r2c2, r2c3 = st.columns(3)
        r2c1.metric("Sharpe Ratio", f"{metrics['Sharpe']:.2f}")
        r2c2.metric("Sortino Ratio", f"{metrics['Sortino']:.2f}")
        r2c3.metric("Treynor Ratio", f"{metrics['Treynor']:.2f}" if not np.isnan(metrics['Treynor']) else "N/A")
        st.markdown("##### Tail Risk (Daily)")
        r3c1, r3c2 = st.columns(2)
        r3c1.metric("VaR (95%)", f"{metrics['VaR (95%)'] * 100:.2f}%")
        r3c2.metric("CVaR / ES (95%)", f"{metrics['ES (95%)'] * 100:.2f}%")
    st.markdown("---")
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("##### Efficient Frontier")
        fig3, ax3 = plt.subplots(figsize=(8, 5))
        num_portfolios = 50000
        ret_arr = np.zeros(num_portfolios)
        vol_arr = np.zeros(num_portfolios)
        sharpe_arr = np.zeros(num_portfolios)
        for i in range(num_portfolios):
            w = np.random.random(len(tickers))
            w /= np.sum(w)
            ret_arr[i] = np.sum(w * exp_returns)
            vol_arr[i] = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
            sharpe_arr[i] = ret_arr[i] / vol_arr[i]
        sc = ax3.scatter(vol_arr, ret_arr, c=sharpe_arr, cmap="plasma", s=15, alpha=0.7)
        cbar = plt.colorbar(sc, ax=ax3)
        cbar.set_label("Sharpe Ratio", color="white")
        cbar.ax.yaxis.set_tick_params(color="white")
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")
        ax3.scatter(metrics["Volatility"], metrics["Return"], c="#00FFFF", s=150, marker="*", edgecolors="white", label="Optimal")
        ax3.set_xlabel("Volatility (Std Dev)", color="white")
        ax3.set_ylabel("Expected Return", color="white")
        legend = ax3.legend()
        frame = legend.get_frame()
        frame.set_facecolor("#2b2d31")
        frame.set_edgecolor("white")
        for text in legend.get_texts():
            text.set_color("white")
        st.pyplot(fig3, use_container_width=True)
    with col4:
        st.markdown("##### Portfolio vs Benchmark (NIFTY)")
        fig4, ax4 = plt.subplots(figsize=(8, 5))
        cum_port = (1 + hist_port_returns).cumprod()
        ax4.plot(cum_port.index, cum_port, label='Optimized Portfolio', color='#00FFFF', linewidth=2)
        if market_returns is not None:
            common_idx = hist_port_returns.index.intersection(market_returns.index)
            if not common_idx.empty:
                cum_nifty = (1 + market_returns.loc[common_idx]).cumprod()
                ax4.plot(cum_nifty.index, cum_nifty, label='NIFTY 50 (^NSEI)', color='#FFFF00', linewidth=2, linestyle='--')
        ax4.set_xlabel('Date', color='white')
        ax4.set_ylabel('Cumulative Return (Growth of $1)', color='white')
        ax4.grid(True, color='#444', linestyle=':', alpha=0.6)
        legend = ax4.legend()
        frame = legend.get_frame()
        frame.set_facecolor('#2b2d31')
        frame.set_edgecolor('white')
        for text in legend.get_texts():
            text.set_color("white")
        st.pyplot(fig4, use_container_width=True)
    st.markdown("---")
    st.markdown("##### Risk Analysis")
    col5, col6 = st.columns(2)
    with col5:
        st.markdown("###### Distribution of Daily Portfolio Returns")
        fig5, ax5 = plt.subplots(figsize=(8, 4.5))
        ax5.hist(hist_port_returns, bins=40, density=True, color='#AA00FF', alpha=0.6, label='Daily Returns')
        mu, std = norm.fit(hist_port_returns)
        xmin, xmax = ax5.get_xlim()
        x = np.linspace(xmin, xmax, 100)
        p = norm.pdf(x, mu, std)
        ax5.plot(x, p, 'w', linewidth=2, label='Normal Dist.')
        var_95_val = np.percentile(hist_port_returns, 5)
        var_99_val = np.percentile(hist_port_returns, 1)
        ax5.axvline(var_95_val, color='#FFFF00', linestyle='--', linewidth=1.5, label='95% VaR')
        ax5.axvline(var_99_val, color='#FF0000', linestyle='--', linewidth=1.5, label='99% VaR')
        ax5.set_xlabel('Daily Return', color='white')
        ax5.set_ylabel('Density', color='white')
        legend = ax5.legend(loc='upper left')
        frame = legend.get_frame()
        frame.set_facecolor('#2b2d31')
        frame.set_edgecolor('white')
        for text in legend.get_texts():
            text.set_color("white")
        st.pyplot(fig5, use_container_width=True)
    with col6:
        st.markdown("###### Correlation Matrix")
        fig6, ax6 = plt.subplots(figsize=(8, 4.5))
        sns.heatmap(daily_returns.corr(), annot=True, cmap='coolwarm', ax=ax6, fmt=".2f", vmin=-1, vmax=1, cbar_kws={'ticks': [-1, 0, 1]})
        st.pyplot(fig6, use_container_width=True)
    st.markdown("###### Risk Contribution by Asset")
    risk_contrib_pct = calculate_risk_contribution(weights, cov_matrix) * 100
    fig7, ax7 = plt.subplots(figsize=(12, 4))
    bars = ax7.bar(tickers, risk_contrib_pct, color=NEON_PALETTE[:len(tickers)])
    ax7.set_ylabel('% Risk Contribution', color='white')
    ax7.set_xlabel('Asset', color='white')
    ax7.grid(axis='y', color='#444', linestyle=':', alpha=0.6)
    for bar in bars:
        height = bar.get_height()
        ax7.text(bar.get_x() + bar.get_width() / 2., height, f'{height:.1f}%', ha='center', va='bottom', color='white', fontsize=10, fontweight='bold')
    st.pyplot(fig7, use_container_width=True)

with st.sidebar:
    st.title("MVO Model")
    st.markdown("""
        <div class="created-by-label">Created by:</div>
        <a href="https://www.linkedin.com/in/srujal-gadhave-18315628b/" target="_blank" class="created-by-link">
            <span class="linkedin-icon">in</span> Srujal Gadhave
        </a>
    """, unsafe_allow_html=True)
    st.markdown("### Portfolio Inputs")
    st.text_input("Ticker Symbol", key="ticker_input", placeholder="e.g. AAPL")
    st.number_input("Expected Return (%)", min_value=0.0, max_value=100.0, value=10.0, key="return_input")
    st.button("Add Asset", on_click=add_asset)
    st.markdown("### Current Assets")
    if st.session_state['portfolio_data']:
        df = pd.DataFrame(list(st.session_state['portfolio_data'].items()), columns=['Ticker', 'Return %'])
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.multiselect("Remove Assets", options=list(st.session_state['portfolio_data'].keys()), key="assets_to_remove")
        st.button("Remove Selected", on_click=remove_assets)
    else:
        st.info("No assets added yet.", icon="ℹ️")
    st.markdown("---")
    st.button("RUN OPTIMIZATION", type="primary", on_click=run_optimization)
if not st.session_state.get('portfolio_data'):
    st.markdown("## Welcome to the Dashboard")
    st.markdown("Use the **sidebar** to add stocks and expected returns to begin.")
