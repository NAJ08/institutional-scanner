"""
Simplified Institutional Scanner for Indian Stock Market (Nifty 500)
Built by: Senior Quantitative Developer
Framework: Streamlit
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
from io import StringIO
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="Institutional Scanner | Nifty 500",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stDataFrame {
        border: 2px solid #1f77b4;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# ==================== DATA FETCHING & CACHING ====================

@st.cache_data(ttl=3600)
def fetch_nifty500_universe():
    """Fetch Nifty 500 stock list from NSE Archives"""
    try:
        url = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        df = pd.read_csv(StringIO(response.text))
        df['YF_Symbol'] = df['Symbol'].astype(str) + '.NS'
        return df
    except Exception as e:
        st.error(f"❌ Failed to fetch Nifty 500 data: {e}")
        return pd.DataFrame()

@st.cache_data(ttl=1800)
def get_sector_index_mapping():
    """Map Industry to Yahoo Finance Sector Indices"""
    return {
        'Automobile': '^CNXAUTO',
        'Bank': '^NSEBANK',
        'Financial Services': '^NSEBANK',
        'IT': '^CNXIT',
        'Information Technology': '^CNXIT',
        'Pharma': '^CNXPHARMA',
        'Pharmaceuticals': '^CNXPHARMA',
        'FMCG': '^CNXFMCG',
        'Consumer Goods': '^CNXFMCG',
        'Metal': '^CNXMETAL',
        'Metals & Mining': '^CNXMETAL',
        'Media & Entertainment': '^CNXMEDIA',
        'Media': '^CNXMEDIA',
        'Realty': '^CNXREALTY',
        'Real Estate': '^CNXREALTY',
        'Energy': '^CNXENERGY',
        'Oil & Gas': '^CNXENERGY',
        'Infrastructure': '^CNXINFRA',
        'PSU Bank': '^CNXPSUBANK',
    }

def get_sector_index(industry):
    """Get sector index for a given industry"""
    sector_map = get_sector_index_mapping()
    return sector_map.get(industry, '^NSEI')

# ==================== TECHNICAL ANALYSIS FUNCTIONS ====================

def flatten_multiindex_columns(df):
    """Flatten multi-index columns from batch yfinance download"""
    if isinstance(df.columns, pd.MultiIndex):
        # For single ticker, just take the first level
        if len(df.columns.levels[1]) == 1:
            df.columns = df.columns.get_level_values(0)
        else:
            # For multiple tickers, join the levels
            df.columns = ['_'.join(col).strip() for col in df.columns.values]
    return df

def calculate_rsi(series, period=14):
    """Calculate RSI indicator"""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_sma(series, period):
    """Calculate Simple Moving Average"""
    return series.rolling(window=period).mean()

def calculate_supertrend(high, low, close, period=20, multiplier=2):
    """Calculate Supertrend indicator"""
    # ATR calculation
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    
    # Basic bands
    hl_avg = (high + low) / 2
    upper_band = hl_avg + (multiplier * atr)
    lower_band = hl_avg - (multiplier * atr)
    
    # Supertrend calculation
    supertrend = pd.Series(index=close.index, dtype=float)
    direction = pd.Series(index=close.index, dtype=float)
    
    for i in range(period, len(close)):
        if i == period:
            supertrend.iloc[i] = upper_band.iloc[i] if close.iloc[i] <= hl_avg.iloc[i] else lower_band.iloc[i]
            direction.iloc[i] = -1 if close.iloc[i] <= hl_avg.iloc[i] else 1
        else:
            # Update supertrend based on previous values
            if close.iloc[i] > supertrend.iloc[i-1]:
                supertrend.iloc[i] = lower_band.iloc[i]
                direction.iloc[i] = 1
            elif close.iloc[i] < supertrend.iloc[i-1]:
                supertrend.iloc[i] = upper_band.iloc[i]
                direction.iloc[i] = -1
            else:
                supertrend.iloc[i] = supertrend.iloc[i-1]
                direction.iloc[i] = direction.iloc[i-1]
    
    return supertrend, direction

def calculate_technicals(df, rsi_period=14, sma_short=50, sma_long=200):
    """Calculate technical indicators with configurable parameters"""
    try:
        df = df.copy()
        
        # Ensure single-level columns
        df = flatten_multiindex_columns(df)
        
        # RSI
        df['RSI'] = calculate_rsi(df['Close'], period=rsi_period)
        
        # Moving Averages
        df['SMA_50'] = calculate_sma(df['Close'], period=sma_short)
        df['SMA_200'] = calculate_sma(df['Close'], period=sma_long)
        
        # Supertrend for backtesting
        supertrend, direction = calculate_supertrend(
            df['High'], df['Low'], df['Close'], 
            period=20, multiplier=2
        )
        df['Supertrend'] = supertrend
        df['Supertrend_Direction'] = direction
        
        return df
    except Exception as e:
        st.warning(f"⚠️ Technical calculation error: {e}")
        return df


def calculate_relative_strength(stock_df, benchmark_df, period=105):
    """Calculate Relative Strength: Stock Performance vs Benchmark"""
    try:
        if len(stock_df) < period or len(benchmark_df) < period:
            return None
        
        stock_perf = stock_df['Close'].pct_change(periods=period).iloc[-1]
        bench_perf = benchmark_df['Close'].pct_change(periods=period).iloc[-1]
        
        rs = ((1 + stock_perf) / (1 + bench_perf) - 1) * 100
        return round(rs, 2)
    except Exception as e:
        return None

# ==================== SCANNER LOGIC ====================

def run_scanner(universe_df, config):
    """
    Main scanner function with configurable parameters
    config: dict with RSI_threshold, SMA_short, SMA_long, RS_period, etc.
    """
    results = []
    total_stocks = len(universe_df)
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Download Nifty 50 data for RS calculation
    status_text.text("📥 Downloading Nifty 50 benchmark data...")
    try:
        nifty_df = yf.download('^NSEI', period='1y', auto_adjust=True, progress=False)
        nifty_df = flatten_multiindex_columns(nifty_df)
    except Exception as e:
        st.error(f"❌ Failed to download Nifty data: {e}")
        return pd.DataFrame()
    
    # Scan each stock
    for idx, row in universe_df.iterrows():
        ticker = row['YF_Symbol']
        company = row['Company Name']
        industry = row.get('Industry', 'Unknown')
        
        progress_bar.progress((idx + 1) / total_stocks)
        status_text.text(f"🔍 Scanning {idx + 1}/{total_stocks}: {company}")
        
        try:
            # Download stock data
            stock_df = yf.download(ticker, period='1y', auto_adjust=True, progress=False)
            
            if stock_df.empty or len(stock_df) < config['sma_long']:
                continue
            
            stock_df = flatten_multiindex_columns(stock_df)
            
            # Calculate technicals
            stock_df = calculate_technicals(
                stock_df, 
                rsi_period=config['rsi_period'],
                sma_short=config['sma_short'],
                sma_long=config['sma_long']
            )
            
            latest = stock_df.iloc[-1]
            current_price = latest['Close']
            rsi = latest.get('RSI', 0)
            sma_50 = latest.get('SMA_50', 0)
            sma_200 = latest.get('SMA_200', 0)
            
            # Filter: Trend + Momentum
            if pd.isna(rsi) or pd.isna(sma_50) or pd.isna(sma_200):
                continue
            
            trend_ok = current_price > sma_50 and current_price > sma_200
            momentum_ok = rsi > config['rsi_threshold']
            
            if not (trend_ok and momentum_ok):
                continue
            
            # Calculate RS metrics
            rs_105 = calculate_relative_strength(stock_df, nifty_df, period=config['rs_long_period'])
            
            # Fetch sector index and calculate sector RS
            sector_index = get_sector_index(industry)
            try:
                sector_df = yf.download(sector_index, period='6mo', auto_adjust=True, progress=False)
                sector_df = flatten_multiindex_columns(sector_df)
                
                rs_sector = calculate_relative_strength(stock_df, sector_df, period=config['rs_short_period'])
                sector_vs_nifty = calculate_relative_strength(sector_df, nifty_df, period=config['rs_short_period'])
            except:
                rs_sector = None
                sector_vs_nifty = None
            
            # Institutional Holdings
            inst_hold_pct = 0
            try:
                ticker_obj = yf.Ticker(ticker)
                info = ticker_obj.info
                inst_hold_pct = info.get('heldPercentInstitutions', 0) * 100
            except:
                inst_hold_pct = 0
            
            # Scoring & Tagging
            score = 0
            tags = []
            
            if rs_105 and rs_105 > 5:
                score += 2
                tags.append("💪 Strong RS-105")
            
            if rs_sector and rs_sector > 3:
                score += 2
                tags.append("🎯 Sector Leader")
            
            if inst_hold_pct > config['inst_threshold']:
                score += 3
                tags.append("★ Inst. Favorite")
            
            if rsi > 70:
                score += 1
                tags.append("🔥 Hot Momentum")
            
            results.append({
                'Ticker': ticker.replace('.NS', ''),
                'Company': company,
                'Industry': industry,
                'Price': round(current_price, 2),
                'RSI': round(rsi, 1),
                'RS(105)': rs_105 if rs_105 else 'N/A',
                'RS(Sector)': rs_sector if rs_sector else 'N/A',
                'Sector_vs_Nifty': sector_vs_nifty if sector_vs_nifty else 'N/A',
                'Inst_Hold_%': round(inst_hold_pct, 1),
                'Score': score,
                'Tags': ' | '.join(tags) if tags else '-'
            })
            
        except Exception as e:
            # Skip problematic stocks silently
            continue
    
    progress_bar.empty()
    status_text.empty()
    
    if not results:
        st.warning("⚠️ No stocks passed the filters. Try relaxing the criteria.")
        return pd.DataFrame()
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Score', ascending=False).reset_index(drop=True)
    
    return results_df

# ==================== BACKTEST LOGIC ====================

def run_backtest(ticker, duration_years, config):
    """
    Simple backtest: Buy when RSI > 60 + Price > 200 SMA
    Sell when Price closes below Supertrend
    """
    st.subheader(f"📈 Backtesting {ticker}")
    
    # Download data
    period = f"{duration_years}y"
    ticker_yf = ticker if '.NS' in ticker else f"{ticker}.NS"
    
    try:
        df = yf.download(ticker_yf, period=period, auto_adjust=True, progress=False)
        
        if df.empty:
            st.error("❌ No data available for this ticker.")
            return
        
        df = flatten_multiindex_columns(df)
        df = calculate_technicals(df, rsi_period=config['rsi_period'], sma_long=config['sma_long'])
        
        # Strategy signals
        df['Buy_Signal'] = (df['RSI'] > config['rsi_threshold']) & (df['Close'] > df['SMA_200'])
        df['Sell_Signal'] = df['Close'] < df['Supertrend']
        
        # Simulate trades
        trades = []
        position = None
        
        for idx, row in df.iterrows():
            if position is None and row['Buy_Signal']:
                position = {
                    'Entry_Date': idx,
                    'Entry_Price': row['Close']
                }
            elif position is not None and row['Sell_Signal']:
                exit_price = row['Close']
                pnl_pct = ((exit_price - position['Entry_Price']) / position['Entry_Price']) * 100
                
                trades.append({
                    'Entry_Date': position['Entry_Date'],
                    'Entry_Price': round(position['Entry_Price'], 2),
                    'Exit_Date': idx,
                    'Exit_Price': round(exit_price, 2),
                    'PnL_%': round(pnl_pct, 2)
                })
                position = None
        
        # Display results
        col1, col2, col3 = st.columns(3)
        
        if trades:
            total_return = sum([t['PnL_%'] for t in trades])
            avg_return = total_return / len(trades)
            win_rate = len([t for t in trades if t['PnL_%'] > 0]) / len(trades) * 100
            
            col1.metric("Total Return %", f"{round(total_return, 2)}%")
            col2.metric("Avg. Return per Trade", f"{round(avg_return, 2)}%")
            col3.metric("Win Rate", f"{round(win_rate, 1)}%")
            
            # Trade log
            st.subheader("📋 Trade Log")
            trades_df = pd.DataFrame(trades)
            st.dataframe(trades_df, use_container_width=True)
        else:
            st.warning("⚠️ No trades generated in this period.")
            col1.metric("Total Return %", "0%")
        
        # Chart
        st.subheader("📊 Price vs Supertrend")
        chart_df = df[['Close', 'Supertrend']].dropna()
        st.line_chart(chart_df)
        
    except Exception as e:
        st.error(f"❌ Backtest error: {e}")

# ==================== SMART SEARCH ====================

def smart_search(universe_df, query):
    """Search by partial company name and return matching tickers"""
    if not query:
        return []
    
    matches = universe_df[
        universe_df['Company Name'].str.contains(query, case=False, na=False)
    ]
    
    if matches.empty:
        return []
    
    return matches[['Company Name', 'Symbol']].head(10)

# ==================== MAIN APP ====================

def main():
    st.markdown('<div class="main-header">📊 Institutional Scanner - Nifty 500</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Simplified Scanner with Configurable Parameters</div>', unsafe_allow_html=True)
    
    # Load universe
    universe_df = fetch_nifty500_universe()
    
    if universe_df.empty:
        st.error("❌ Failed to load stock universe. Please check your connection.")
        return
    
    st.success(f"✅ Loaded {len(universe_df)} stocks from Nifty 500")
    
    # ==================== SIDEBAR ====================
    st.sidebar.header("🎛️ Configuration Panel")
    
    # Smart Search
    st.sidebar.subheader("🔍 Smart Search")
    search_query = st.sidebar.text_input("Search by Company Name", placeholder="e.g., Tata, Reliance")
    
    if search_query:
        search_results = smart_search(universe_df, search_query)
        if not search_results.empty:
            st.sidebar.success(f"Found {len(search_results)} matches:")
            st.sidebar.dataframe(search_results, use_container_width=True)
        else:
            st.sidebar.warning("No matches found.")
    
    st.sidebar.markdown("---")
    
    # Configurable Parameters
    st.sidebar.subheader("⚙️ Indicator Settings")
    
    rsi_period = st.sidebar.slider("RSI Period", 5, 30, 14)
    rsi_threshold = st.sidebar.slider("RSI Threshold (Buy)", 40, 80, 60)
    
    sma_short = st.sidebar.slider("Short SMA", 20, 100, 50)
    sma_long = st.sidebar.slider("Long SMA", 100, 250, 200)
    
    rs_long_period = st.sidebar.slider("RS Long Period (vs Nifty)", 50, 150, 105)
    rs_short_period = st.sidebar.slider("RS Short Period (vs Sector)", 30, 90, 55)
    
    inst_threshold = st.sidebar.slider("Institutional Holding % Threshold", 5.0, 30.0, 15.0, 0.5)
    
    # Store config
    config = {
        'rsi_period': rsi_period,
        'rsi_threshold': rsi_threshold,
        'sma_short': sma_short,
        'sma_long': sma_long,
        'rs_long_period': rs_long_period,
        'rs_short_period': rs_short_period,
        'inst_threshold': inst_threshold
    }
    
    st.sidebar.markdown("---")
    st.sidebar.info("💡 **Tip:** Adjust sliders to experiment with different indicator settings!")
    
    # ==================== TABS ====================
    tab1, tab2 = st.tabs(["🔎 The Scanner", "🧪 Backtest Lab"])
    
    # TAB 1: SCANNER
    with tab1:
        st.header("🔎 Technical + Institutional Scanner")
        
        st.markdown("""
        **Filters Applied:**
        - ✅ Trend: Price > 50 SMA AND Price > 200 SMA
        - ✅ Momentum: RSI > Threshold
        - ✅ Relative Strength: Stock vs Nifty & Sector
        - ✅ Institutional Holdings > Threshold
        """)
        
        if st.button("🚀 Run Scan", type="primary"):
            with st.spinner("🔍 Scanning Nifty 500..."):
                results_df = run_scanner(universe_df, config)
            
            if not results_df.empty:
                st.success(f"✅ Found {len(results_df)} stocks matching criteria!")
                st.dataframe(
                    results_df,
                    use_container_width=True,
                    height=400
                )
                
                # Download option
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name=f"scanner_results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv"
                )
    
    # TAB 2: BACKTEST LAB
    with tab2:
        st.header("🧪 Backtest Lab (Adjustable Duration)")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Auto-fill from search if available
            default_ticker = ""
            if search_query and not search_results.empty:
                default_ticker = search_results.iloc[0]['Symbol']
            
            ticker_input = st.text_input(
                "Enter Ticker Symbol (without .NS)",
                value=default_ticker,
                placeholder="e.g., TCS, INFY, RELIANCE"
            )
        
        with col2:
            duration_years = st.slider("Backtest Duration (Years)", 1, 5, 2)
        
        st.markdown("---")
        
        st.markdown(f"""
        **Strategy:**
        - 📈 **Buy:** RSI > {config['rsi_threshold']} AND Price > {config['sma_long']} SMA
        - 📉 **Sell:** Price closes below Supertrend(20, 2)
        """)
        
        if st.button("▶️ Run Backtest", type="primary"):
            if ticker_input:
                run_backtest(ticker_input, duration_years, config)
            else:
                st.warning("⚠️ Please enter a ticker symbol.")

if __name__ == "__main__":
    main()
