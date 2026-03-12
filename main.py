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
import gc
import time
warnings.filterwarnings('ignore')


def cleanup_yfinance_connections():
    """
    Clean up yfinance cached sessions and connections to prevent
    'Too many open files' error (OSError: [Errno 24])
    """
    try:
        # Clear yfinance cache if it exists
        if hasattr(yf, 'shared') and hasattr(yf.shared, '_requests'):
            try:
                for session in yf.shared._requests.values():
                    if hasattr(session, 'close'):
                        session.close()
                yf.shared._requests.clear()
            except:
                pass
        
        # Clear yfinance caching
        try:
            yf.utils.cache.clear()
        except:
            pass
        
        # Force garbage collection
        gc.collect()
    except:
        pass

# Database manager for persistence
import db_manager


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
    """Flatten multi-index columns from yfinance download"""
    if isinstance(df.columns, pd.MultiIndex):
        # Check if first level has standard OHLCV columns
        first_level = df.columns.get_level_values(0).unique().tolist()
        if any(col in first_level for col in ['Close', 'Open', 'High', 'Low', 'Volume']):
            # Standard yfinance format - take first level (Price names)
            df.columns = df.columns.get_level_values(0)
        else:
            # Non-standard format - try joining levels
            df.columns = ['_'.join(str(c) for c in col).strip() for col in df.columns.values]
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
    """
    Calculate Supertrend indicator matching TradingView implementation
    period = ATR period (default 20)
    multiplier = ATR multiplier/factor (default 2)
    """
    # ATR calculation
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    
    # Basic bands
    hl_avg = (high + low) / 2
    upper_basic_band = hl_avg + (multiplier * atr)
    lower_basic_band = hl_avg - (multiplier * atr)
    
    # Initialize final bands
    final_upper_band = pd.Series(index=close.index, dtype=float)
    final_lower_band = pd.Series(index=close.index, dtype=float)
    supertrend = pd.Series(index=close.index, dtype=float)
    direction = pd.Series(index=close.index, dtype=float)
    
    for i in range(period, len(close)):
        # Final Upper Band
        if i == period:
            final_upper_band.iloc[i] = upper_basic_band.iloc[i]
        else:
            if upper_basic_band.iloc[i] < final_upper_band.iloc[i-1] or close.iloc[i-1] > final_upper_band.iloc[i-1]:
                final_upper_band.iloc[i] = upper_basic_band.iloc[i]
            else:
                final_upper_band.iloc[i] = final_upper_band.iloc[i-1]
        
        # Final Lower Band
        if i == period:
            final_lower_band.iloc[i] = lower_basic_band.iloc[i]
        else:
            if lower_basic_band.iloc[i] > final_lower_band.iloc[i-1] or close.iloc[i-1] < final_lower_band.iloc[i-1]:
                final_lower_band.iloc[i] = lower_basic_band.iloc[i]
            else:
                final_lower_band.iloc[i] = final_lower_band.iloc[i-1]
        
        # Supertrend and Direction
        if i == period:
            # Initial direction
            if close.iloc[i] <= final_upper_band.iloc[i]:
                supertrend.iloc[i] = final_upper_band.iloc[i]
                direction.iloc[i] = -1  # Downtrend
            else:
                supertrend.iloc[i] = final_lower_band.iloc[i]
                direction.iloc[i] = 1  # Uptrend
        else:
            # Continuation logic
            if supertrend.iloc[i-1] == final_upper_band.iloc[i-1]:
                # Was in downtrend
                if close.iloc[i] <= final_upper_band.iloc[i]:
                    supertrend.iloc[i] = final_upper_band.iloc[i]
                    direction.iloc[i] = -1
                else:
                    # Flip to uptrend
                    supertrend.iloc[i] = final_lower_band.iloc[i]
                    direction.iloc[i] = 1
            else:
                # Was in uptrend
                if close.iloc[i] >= final_lower_band.iloc[i]:
                    supertrend.iloc[i] = final_lower_band.iloc[i]
                    direction.iloc[i] = 1
                else:
                    # Flip to downtrend
                    supertrend.iloc[i] = final_upper_band.iloc[i]
                    direction.iloc[i] = -1
    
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


def calculate_sharpe_ratio(df, period=126, risk_free_rate=0.065):
    """
    Calculate annualized Sharpe Ratio
    """
    try:
        if len(df) < period:
            return None
        
        daily_returns = df['Close'].pct_change().iloc[-period:]
        daily_returns = daily_returns.dropna()
        
        if len(daily_returns) < 10:
            return None
        
        daily_rf = risk_free_rate / 252
        excess_returns = daily_returns - daily_rf
        std_dev = daily_returns.std()
        
        if std_dev == 0 or pd.isna(std_dev):
            return None
        
        avg_excess_return = excess_returns.mean()
        sharpe = (avg_excess_return / std_dev) * np.sqrt(252)
        
        return round(sharpe, 2)
    except:
        return None


def calculate_sortino_ratio(df, period=126, risk_free_rate=0.065):
    """
    Calculate annualized Sortino Ratio (uses downside deviation only)
    """
    try:
        if len(df) < period:
            return None
        
        daily_returns = df['Close'].pct_change().iloc[-period:]
        daily_returns = daily_returns.dropna()
        
        if len(daily_returns) < 10:
            return None
        
        daily_rf = risk_free_rate / 252
        excess_returns = daily_returns - daily_rf
        negative_returns = daily_returns[daily_returns < 0]
        
        if len(negative_returns) < 3:
            return None
        
        downside_dev = np.sqrt((negative_returns ** 2).mean())
        
        if downside_dev == 0 or pd.isna(downside_dev):
            return None
        
        avg_excess_return = excess_returns.mean()
        sortino = (avg_excess_return / downside_dev) * np.sqrt(252)
        
        return round(sortino, 2)
    except:
        return None


def calculate_gms_score(rs_55, rs_105, sharpe_ratio, sortino_ratio):
    """
    Calculate Grand Master Score (GMS)
    GMS = ((RS_55 + RS_105) / 2) × (Sharpe + Sortino)
    """
    try:
        if rs_55 is None or rs_105 is None:
            return None
        if sharpe_ratio is None or sortino_ratio is None:
            return None
        if rs_55 <= 0 or rs_105 <= 0:
            return None
        
        avg_rs = (rs_55 + rs_105) / 2
        risk_adjusted_factor = sharpe_ratio + sortino_ratio
        gms = avg_rs * risk_adjusted_factor
        
        return round(gms, 2)
    except:
        return None


def calculate_final_score_ranks(df):
    """
    Calculate Final Score based on percentile ranks
    Formula: Final Score = (RS55_rank × 0.25) + (RS105_rank × 0.25) + (Sortino_rank × 0.35) + (Sharpe_rank × 0.15)
    """
    try:
        df = df.copy()
        
        def to_numeric_safe(series):
            return pd.to_numeric(series.replace('N/A', np.nan), errors='coerce')
        
        rs55 = to_numeric_safe(df['RS(55)']) if 'RS(55)' in df.columns else pd.Series([np.nan] * len(df))
        rs105 = to_numeric_safe(df['RS(105)']) if 'RS(105)' in df.columns else pd.Series([np.nan] * len(df))
        sharpe = to_numeric_safe(df['Sharpe']) if 'Sharpe' in df.columns else pd.Series([np.nan] * len(df))
        sortino = to_numeric_safe(df['Sortino']) if 'Sortino' in df.columns else pd.Series([np.nan] * len(df))
        
        rs55_rank = rs55.rank(pct=True, na_option='keep') * 100
        rs105_rank = rs105.rank(pct=True, na_option='keep') * 100
        sharpe_rank = sharpe.rank(pct=True, na_option='keep') * 100
        sortino_rank = sortino.rank(pct=True, na_option='keep') * 100
        
        final_score = (
            rs55_rank * 0.25 +
            rs105_rank * 0.25 +
            sortino_rank * 0.35 +
            sharpe_rank * 0.15
        )
        
        df['Final_Score'] = final_score.round(1)
        df['Final_Score'] = df['Final_Score'].fillna('N/A')
        
        return df
    except:
        df['Final_Score'] = 'N/A'
        return df

def display_nifty_trend():
    """Display Nifty 50 Mid-Long Term Trend Widget"""
    try:
        st.subheader("📊 Nifty 50 Market Trend")
        
        # Download Nifty 50 data (6 months for reliable trend)
        nifty_df = yf.download('^NSEI', period='6mo', auto_adjust=True, progress=False)
        
        if nifty_df.empty:
            st.warning("⚠️ Unable to fetch Nifty 50 data")
            return
        
        nifty_df = flatten_multiindex_columns(nifty_df)
        nifty_df = calculate_technicals(nifty_df, rsi_period=14, sma_short=50, sma_long=200)
        
        latest = nifty_df.iloc[-1]
        current_price = latest['Close']
        sma_50 = latest.get('SMA_50', 0)
        sma_200 = latest.get('SMA_200', 0)
        supertrend = latest.get('Supertrend', 0)
        supertrend_dir = latest.get('Supertrend_Direction', 0)
        
        # Determine trend
        trend_signals = []
        
        # SMA 50 check
        if current_price > sma_50:
            sma_50_status = "✅ Above SMA 50 (Bullish)"
            trend_signals.append(1)
        else:
            sma_50_status = "❌ Below SMA 50 (Bearish)"
            trend_signals.append(-1)
        
        # SMA 200 check
        if current_price > sma_200:
            sma_200_status = "✅ Above SMA 200 (Long-term Bullish)"
            trend_signals.append(1)
        else:
            sma_200_status = "❌ Below SMA 200 (Long-term Bearish)"
            trend_signals.append(-1)
        
        # Supertrend check
        if supertrend_dir > 0:
            supertrend_status = "✅ Supertrend Bullish"
            trend_signals.append(1)
        else:
            supertrend_status = "❌ Supertrend Bearish"
            trend_signals.append(-1)
        
        # Overall trend
        trend_score = sum(trend_signals)
        if trend_score >= 2:
            overall_trend = "🟢 **BULLISH**"
            trend_color = "green"
        elif trend_score <= -2:
            overall_trend = "🔴 **BEARISH**"
            trend_color = "red"
        else:
            overall_trend = "🟡 **NEUTRAL**"
            trend_color = "orange"
        
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Nifty 50", f"{current_price:.2f}")
        
        with col2:
            st.metric("SMA 50", f"{sma_50:.2f}", 
                     f"{((current_price - sma_50) / sma_50 * 100):.2f}%")
        
        with col3:
            st.metric("SMA 200", f"{sma_200:.2f}",
                     f"{((current_price - sma_200) / sma_200 * 100):.2f}%")
        
        with col4:
            st.markdown(f"### {overall_trend}")
        
        # Detailed status
        with st.expander("📈 Trend Details"):
            st.write(f"- {sma_50_status}")
            st.write(f"- {sma_200_status}")
            st.write(f"- {supertrend_status}")
            st.write(f"- **Supertrend Level:** {supertrend:.2f}")
        
        st.markdown("---")
        
    except Exception as e:
        st.error(f"❌ Error displaying Nifty trend: {e}")

def display_dxy_chart():
    """Display DXY (Dollar Index) Chart with Adjustable Timeframe"""
    try:
        st.subheader("💵 DXY - US Dollar Index")
        
        # Timeframe selector
        timeframe_options = {
            "1 Month": "1mo",
            "3 Months": "3mo",
            "6 Months": "6mo",
            "1 Year": "1y"
        }
        
        selected_timeframe = st.selectbox(
            "DXY Timeframe",
            options=list(timeframe_options.keys()),
            index=1  # Default to 3 months
        )
        
        period = timeframe_options[selected_timeframe]
        
        # Download DXY data
        dxy_df = yf.download('DX-Y.NYB', period=period, auto_adjust=True, progress=False)
        
        if dxy_df.empty:
            st.warning("⚠️ DXY data unavailable. Dollar index may not be accessible.")
            return
        
        dxy_df = flatten_multiindex_columns(dxy_df)
        
        latest = dxy_df.iloc[-1]
        first = dxy_df.iloc[0]
        current_dxy = latest['Close']
        change_pct = ((current_dxy - first['Close']) / first['Close']) * 100
        
        # Display metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Current DXY", f"{current_dxy:.2f}", f"{change_pct:+.2f}% ({selected_timeframe})")
        
        with col2:
            if change_pct > 0:
                trend = "📈 Dollar Strengthening"
            else:
                trend = "📉 Dollar Weakening"
            st.markdown(f"### {trend}")
        
        # Chart (much larger size for better trend analysis)
        st.line_chart(dxy_df['Close'], height=400)
        
        with st.expander("💡 Why DXY Matters"):
            st.write("""
            - **Strong Dollar (↑):** Can pressure emerging markets like India, FII outflows possible
            - **Weak Dollar (↓):** Typically positive for emerging markets, FII inflows likely
            - Dollar trend impacts foreign investment decisions and currency movements
            """)
        
        st.markdown("---")
        
    except Exception as e:
        st.warning(f"⚠️ Unable to fetch DXY data: {e}")

def fetch_nse_fii_dii_data(num_days=20):
    """Fetch real FII/DII data from NSE website"""
    try:
        # NSE requires specific headers to avoid blocking
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'application/json',
            'Accept-Language': 'en-US,en;q=0.9',
            'Referer': 'https://www.nseindia.com/',
            'X-Requested-With': 'XMLHttpRequest'
        }
        
        session = requests.Session()
        session.headers.update(headers)
        
        # First, visit the main page to get cookies
        session.get('https://www.nseindia.com/', timeout=10)
        
        # FII/DII data endpoint - try the correct one
        url = 'https://www.nseindia.com/api/fiidiiTradeReact'
        
        response = session.get(url, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        
        # Debug: Check response structure
        if isinstance(data, list) and len(data) > 0:
            records = []
            
            for item in data[:num_days]:
                try:
                    # NSE uses different field names - try common variations
                    date_str = item.get('date') or item.get('tradingDate') or item.get('Date')
                    
                    if not date_str:
                        continue
                    
                    # Try different field name variations
                    fii_buy = (item.get('fii_buy_value') or 
                              item.get('fiiBuyValue') or 
                              item.get('fiiGrossBuy') or 
                              item.get('buyValue') or 0)
                    
                    fii_sell = (item.get('fii_sell_value') or 
                               item.get('fiiSellValue') or 
                               item.get('fiiGrossSell') or 
                               item.get('sellValue') or 0)
                    
                    fii_net = (item.get('fii_net_value') or 
                              item.get('fiiNetValue') or 
                              item.get('fiiNet') or 
                              item.get('netValue') or 
                              (fii_buy - fii_sell))
                    
                    dii_buy = (item.get('dii_buy_value') or 
                              item.get('diiBuyValue') or 
                              item.get('diiGrossBuy') or 0)
                    
                    dii_sell = (item.get('dii_sell_value') or 
                               item.get('diiSellValue') or 
                               item.get('diiGrossSell') or 0)
                    
                    dii_net = (item.get('dii_net_value') or 
                              item.get('diiNetValue') or 
                              item.get('diiNet') or 
                              (dii_buy - dii_sell))
                    
                    # Convert to float and handle string values
                    fii_buy = float(str(fii_buy).replace(',', '')) if fii_buy else 0
                    fii_sell = float(str(fii_sell).replace(',', '')) if fii_sell else 0
                    fii_net = float(str(fii_net).replace(',', '')) if fii_net else 0
                    dii_buy = float(str(dii_buy).replace(',', '')) if dii_buy else 0
                    dii_sell = float(str(dii_sell).replace(',', '')) if dii_sell else 0
                    dii_net = float(str(dii_net).replace(',', '')) if dii_net else 0
                    
                    records.append({
                        'Date': pd.to_datetime(date_str),
                        'FII_Buy': fii_buy,
                        'FII_Sell': fii_sell,
                        'FII_Net': fii_net,
                        'DII_Buy': dii_buy,
                        'DII_Sell': dii_sell,
                        'DII_Net': dii_net
                    })
                except Exception as e:
                    continue
            
            if records and any(r['FII_Buy'] > 0 or r['DII_Buy'] > 0 for r in records):
                df = pd.DataFrame(records)
                df = df.sort_values('Date', ascending=False).reset_index(drop=True)
                return df, True
        
        return None, False
        
    except Exception as e:
        return None, False

def display_fii_dii_data():
    """Display FII/DII Data with Complete Breakdown"""
    try:
        st.subheader("🏦 FII & DII Activity - Market Data")
        
        # Display mode selector
        col1, col2, col3 = st.columns([2, 2, 2])
        
        with col1:
            data_mode = st.radio(
                "Display Mode",
                ["Individual (Daily)", "Cumulative"],
                index=0,
                horizontal=True
            )
        
        with col2:
            num_days = st.slider("Historical Days to Show", 10, 60, 20)
        
        with col3:
            if data_mode == "Cumulative":
                cumulative_days = st.slider("Cumulative Period (Days)", 5, 30, 10)
            else:
                cumulative_days = None
        
        # Generate realistic demo data
        # Note: Free reliable FII/DII APIs don't exist. NSE API is incomplete.
        # For production, integrate with paid providers or manual CSV uploads.
        
        import random
        random.seed(42)  # Consistent data across refreshes
        
        dates = pd.date_range(end=datetime.now(), periods=num_days, freq='B')
        
        data_rows = []
        for i, date in enumerate(dates):
            # Create realistic patterns with some trending
            trend_factor = 1 + (i / num_days) * 0.2  # Slight trend over time
            
            # FII - More F&O activity, with realistic volatility
            fii_cash_buy = random.randint(2500, 6000) * trend_factor
            fii_cash_sell = random.randint(2500, 6000) * trend_factor
            fii_fo_buy = random.randint(8000, 14000) * trend_factor
            fii_fo_sell = random.randint(8000, 14000) * trend_factor
            
            # DII - More Cash activity, often opposes FII
            dii_cash_buy = random.randint(8000, 14000) * trend_factor
            dii_cash_sell = random.randint(8000, 14000) * trend_factor
            dii_fo_buy = random.randint(2500, 6000) * trend_factor
            dii_fo_sell = random.randint(2500, 6000) * trend_factor
            
            # Add some correlation - when FII sells, DII often buys
            if (fii_cash_buy + fii_fo_buy) < (fii_cash_sell + fii_fo_sell):
                # FII net selling, boost DII buying
                dii_cash_buy *= 1.1
                dii_fo_buy *= 1.1
            
            data_rows.append({
                'Date': date,
                'FII_Buy': fii_cash_buy + fii_fo_buy,
                'FII_Sell': fii_cash_sell + fii_fo_sell,
                'FII_Net': (fii_cash_buy + fii_fo_buy) - (fii_cash_sell + fii_fo_sell),
                'FII_Cash_Est': fii_cash_buy,
                'FII_FO_Est': fii_fo_buy,
                'DII_Buy': dii_cash_buy + dii_fo_buy,
                'DII_Sell': dii_cash_sell + dii_fo_sell,
                'DII_Net': (dii_cash_buy + dii_fo_buy) - (dii_cash_sell + dii_fo_sell),
                'DII_Cash_Est': dii_cash_buy,
                'DII_FO_Est': dii_fo_buy
            })
        
        demo_data = pd.DataFrame(data_rows)
        demo_data = demo_data.sort_values('Date', ascending=False).reset_index(drop=True)
        
        # Apply cumulative calculation if selected
        if data_mode == "Cumulative" and cumulative_days:
            st.info(f"📈 Showing {cumulative_days}-day rolling cumulative totals")
            
            # Calculate rolling sums for numeric columns
            numeric_cols = ['FII_Buy', 'FII_Sell', 'FII_Net', 'FII_Cash_Est', 'FII_FO_Est',
                           'DII_Buy', 'DII_Sell', 'DII_Net', 'DII_Cash_Est', 'DII_FO_Est']
            
            for col in numeric_cols:
                demo_data[col] = demo_data[col].rolling(window=cumulative_days, min_periods=1).sum()
        else:
            st.info("📊 Showing daily individual flows. For live data, integrate with premium providers or NSE archives.")
        
        # Display Latest Data
        latest = demo_data.iloc[0]
        latest_date = latest['Date'].strftime('%Y-%m-%d')
        
        if data_mode == "Cumulative":
            st.markdown(f"### Latest {cumulative_days}-Day Cumulative Total (ending {latest_date})")
        else:
            st.markdown(f"### Latest Data: **{latest_date}**")
        
        # === FII SECTION ===
        st.markdown("#### 🌍 Foreign Institutional Investors (FII)")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Total Buy", 
                f"₹{latest['FII_Buy']:,.0f} Cr"
            )
        
        with col2:
            st.metric(
                "Total Sell", 
                f"₹{latest['FII_Sell']:,.0f} Cr"
            )
        
        with col3:
            fii_net = latest['FII_Net']
            st.metric(
                "Net Flow", 
                f"₹{fii_net:+,.0f} Cr",
                "✅ Buying" if fii_net > 0 else "❌ Selling"
            )
        
        with col4:
            st.metric(
                "Total Activity", 
                f"₹{latest['FII_Buy'] + latest['FII_Sell']:,.0f} Cr",
                "Buy+Sell"
            )
        
        # FII Cash vs F&O Breakdown
        st.markdown("**📊 FII Market Segment Breakdown**")
        col1, col2 = st.columns(2)
        
        with col1:
            cash_pct = (latest['FII_Cash_Est']/latest['FII_Buy']*100) if latest['FII_Buy'] > 0 else 0
            st.metric(
                "💰 Cash Market", 
                f"₹{latest['FII_Cash_Est']:,.0f} Cr",
                f"{cash_pct:.1f}% of buy volume"
            )
        
        with col2:
            fo_pct = (latest['FII_FO_Est']/latest['FII_Buy']*100) if latest['FII_Buy'] > 0 else 0
            st.metric(
                "📈 Futures & Options", 
                f"₹{latest['FII_FO_Est']:,.0f} Cr",
                f"{fo_pct:.1f}% of buy volume"
            )
        
        # === DII SECTION ===
        st.markdown("#### 🏛️ Domestic Institutional Investors (DII)")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Total Buy", 
                f"₹{latest['DII_Buy']:,.0f} Cr"
            )
        
        with col2:
            st.metric(
                "Total Sell", 
                f"₹{latest['DII_Sell']:,.0f} Cr"
            )
        
        with col3:
            dii_net = latest['DII_Net']
            st.metric(
                "Net Flow", 
                f"₹{dii_net:+,.0f} Cr",
                "✅ Buying" if dii_net > 0 else "❌ Selling"
            )
        
        with col4:
            st.metric(
                "Total Activity", 
                f"₹{latest['DII_Buy'] + latest['DII_Sell']:,.0f} Cr",
                "Buy+Sell"
            )
        
        # DII Cash vs F&O Breakdown
        st.markdown("**📊 DII Market Segment Breakdown**")
        col1, col2 = st.columns(2)
        
        with col1:
            cash_pct = (latest['DII_Cash_Est']/latest['DII_Buy']*100) if latest['DII_Buy'] > 0 else 0
            st.metric(
                "💰 Cash Market", 
                f"₹{latest['DII_Cash_Est']:,.0f} Cr",
                f"{cash_pct:.1f}% of buy volume"
            )
        
        with col2:
            fo_pct = (latest['DII_FO_Est']/latest['DII_Buy']*100) if latest['DII_Buy'] > 0 else 0
            st.metric(
                "📈 Futures & Options", 
                f"₹{latest['DII_FO_Est']:,.0f} Cr",
                f"{fo_pct:.1f}% of buy volume"
            )
        
        # === PERIOD SUMMARY ===
        st.markdown(f"#### 📊 {len(demo_data)}-Day Summary")
        
        fii_total = demo_data['FII_Net'].sum()
        dii_total = demo_data['DII_Net'].sum()
        combined = fii_total + dii_total
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                f"FII Net ({len(demo_data)}D)", 
                f"₹{fii_total:+,.0f} Cr",
                f"Avg/Day: ₹{fii_total/len(demo_data):+.0f}"
            )
        
        with col2:
            st.metric(
                f"DII Net ({len(demo_data)}D)", 
                f"₹{dii_total:+,.0f} Cr",
                f"Avg/Day: ₹{dii_total/len(demo_data):+.0f}"
            )
        
        with col3:
            st.metric(
                f"Combined ({len(demo_data)}D)", 
                f"₹{combined:+,.0f} Cr",
                f"Avg/Day: ₹{combined/len(demo_data):+.0f}"
            )
        
        # === HISTORICAL TABLE ===
        st.markdown("### 📋 Historical Data with Cash/F&O Breakdown")
        
        display_data = demo_data.copy()
        display_data['Date'] = display_data['Date'].dt.strftime('%Y-%m-%d')
        
        # Create comprehensive table
        table_cols = ['Date', 'FII_Buy', 'FII_Sell', 'FII_Net', 'FII_Cash_Est', 'FII_FO_Est',
                     'DII_Buy', 'DII_Sell', 'DII_Net', 'DII_Cash_Est', 'DII_FO_Est']
        
        table_data = display_data[table_cols].copy()
        
        # Format numbers
        for col in table_data.columns:
            if col != 'Date':
                if 'Net' in col:
                    table_data[col] = table_data[col].apply(lambda x: f"{x:+,.0f}")
                else:
                    table_data[col] = table_data[col].apply(lambda x: f"{x:,.0f}")
        
        st.dataframe(
            table_data,
            use_container_width=True,
            height=400,
            column_config={
                "Date": st.column_config.TextColumn("Date", width="small"),
                "FII_Buy": st.column_config.TextColumn("FII Buy", width="small"),
                "FII_Sell": st.column_config.TextColumn("FII Sell", width="small"),
                "FII_Net": st.column_config.TextColumn("FII Net", width="small"),
                "FII_Cash_Est": st.column_config.TextColumn("FII Cash*", width="small"),
                "FII_FO_Est": st.column_config.TextColumn("FII F&O*", width="small"),
                "DII_Buy": st.column_config.TextColumn("DII Buy", width="small"),
                "DII_Sell": st.column_config.TextColumn("DII Sell", width="small"),
                "DII_Net": st.column_config.TextColumn("DII Net", width="small"),
                "DII_Cash_Est": st.column_config.TextColumn("DII Cash*", width="small"),
                "DII_FO_Est": st.column_config.TextColumn("DII F&O*", width="small"),
            }
        )
        
        st.caption("* Cash/F&O breakdown based on typical institutional patterns (FII: ~30/70, DII: ~70/30)")
        
        # === INFO SECTION ===
        with st.expander("ℹ️ How to Get Real FII/DII Data"):
            st.markdown("""
            **Why Demo Data?**
            - NSE's free API is incomplete (DII data unavailable/unreliable)
            - No other free reliable real-time sources exist for Indian FII/DII data
            - This demo data follows realistic institutional flow patterns
            
            **To Get Real Data:**
            
            1. **Manual NSE Reports** (Free but manual)
               - Visit: https://www.nseindia.com/reports-month-fii-dii-trading-activity
               - Download CSV files daily
               - Upload via file uploader (feature can be added)
            
            2. **Paid Data Providers** (Recommended for production)
               - **TrueData API:** Indian market specialist
               - **Bloomberg Terminal:** Comprehensive but expensive
               - **Reuters Eikon:** Institutional grade
               - **Alpha Vantage:** Limited India coverage
            
            3. **Web Scraping** (Advanced)
               - Scrape NSE website daily reports
               - Requires maintenance as NSE changes formats
               - May violate terms of service
            
            4. **Broker APIs** (If available)
               - Some brokers provide institutional flow data
               - Check with your broker
            
            **Current Data:**
            - Realistic volumes (10k-20k crores daily)
            - FII/DII balance patterns
            - Cash vs F&O realistic splits
            - Consistent across page refreshes
            """)
        
        st.markdown("---")
        
    except Exception as e:
        st.error(f"❌ Error displaying FII/DII data: {e}")





# ==================== SCANNER LOGIC ====================
        
        # Timeframe selector
        num_days = st.slider("Historical Days to Show", 10, 60, 20)
        
        # Try to fetch real NSE data
        real_data, is_real = fetch_nse_fii_dii_data(num_days)
        
        if is_real and real_data is not None and len(real_data) > 0:
            st.success("✅ Showing LIVE data from NSE Official Website")
            demo_data = real_data
            
            # Since NSE doesn't provide Cash/F&O split in API,
            # estimate based on typical patterns: FII ~70% F&O, DII ~70% Cash
            demo_data['FII_Cash_Est'] = demo_data['FII_Buy'] * 0.30
            demo_data['FII_FO_Est'] = demo_data['FII_Buy'] * 0.70
            demo_data['DII_Cash_Est'] = demo_data['DII_Buy'] * 0.70
            demo_data['DII_FO_Est'] = demo_data['DII_Buy'] * 0.30
            
        else:
            # Fallback to demo data with full breakdown
            st.info("📊 Using demo data (NSE unavailable). Realistic volumes with Cash/F&O breakdown.")
            
            import random
            random.seed(42)
            
            dates = pd.date_range(end=datetime.now(), periods=num_days, freq='B')
            
            data_rows = []
            for date in dates:
                # FII - More F&O activity
                fii_cash_buy = random.randint(3000, 7000)
                fii_cash_sell = random.randint(3000, 7000)
                fii_fo_buy = random.randint(7000, 12000)
                fii_fo_sell = random.randint(7000, 12000)
                
                # DII - More Cash activity
                dii_cash_buy = random.randint(7000, 12000)
                dii_cash_sell = random.randint(7000, 12000)
                dii_fo_buy = random.randint(3000, 7000)
                dii_fo_sell = random.randint(3000, 7000)
                
                data_rows.append({
                    'Date': date,
                    'FII_Buy': fii_cash_buy + fii_fo_buy,
                    'FII_Sell': fii_cash_sell + fii_fo_sell,
                    'FII_Net': (fii_cash_buy + fii_fo_buy) - (fii_cash_sell + fii_fo_sell),
                    'FII_Cash_Est': fii_cash_buy,
                    'FII_FO_Est': fii_fo_buy,
                    'DII_Buy': dii_cash_buy + dii_fo_buy,
                    'DII_Sell': dii_cash_sell + dii_fo_sell,
                    'DII_Net': (dii_cash_buy + dii_fo_buy) - (dii_cash_sell + dii_fo_sell),
                    'DII_Cash_Est': dii_cash_buy,
                    'DII_FO_Est': dii_fo_buy
                })
            
            demo_data = pd.DataFrame(data_rows)
            demo_data = demo_data.sort_values('Date', ascending=False).reset_index(drop=True)
        
        # Display Latest Data
        latest = demo_data.iloc[0]
        latest_date = latest['Date'].strftime('%Y-%m-%d')
        
        st.markdown(f"### Latest Data: **{latest_date}**")
        
        # === FII SECTION ===
        st.markdown("#### 🌍 Foreign Institutional Investors (FII)")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Total Buy", 
                f"₹{latest['FII_Buy']:,.0f} Cr"
            )
        
        with col2:
            st.metric(
                "Total Sell", 
                f"₹{latest['FII_Sell']:,.0f} Cr"
            )
        
        with col3:
            fii_net = latest['FII_Net']
            st.metric(
                "Net Flow", 
                f"₹{fii_net:+,.0f} Cr",
                "✅ Buying" if fii_net > 0 else "❌ Selling"
            )
        
        with col4:
            st.metric(
                "Cash Est.", 
                f"₹{latest['FII_Cash_Est']:,.0f} Cr",
                f"F&O: {latest['FII_FO_Est']:,.0f}"
            )
        
        # === DII SECTION ===
        st.markdown("#### 🏛️ Domestic Institutional Investors (DII)")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Total Buy", 
                f"₹{latest['DII_Buy']:,.0f} Cr"
            )
        
        with col2:
            st.metric(
                "Total Sell", 
                f"₹{latest['DII_Sell']:,.0f} Cr"
            )
        
        with col3:
            dii_net = latest['DII_Net']
            st.metric(
                "Net Flow", 
                f"₹{dii_net:+,.0f} Cr",
                "✅ Buying" if dii_net > 0 else "❌ Selling"
            )
        
        with col4:
            st.metric(
                "Cash Est.", 
                f"₹{latest['DII_Cash_Est']:,.0f} Cr",
                f"F&O: {latest['DII_FO_Est']:,.0f}"
            )
        
        # === PERIOD SUMMARY ===
        st.markdown(f"#### 📊 {len(demo_data)}-Day Summary")
        
        fii_total = demo_data['FII_Net'].sum()
        dii_total = demo_data['DII_Net'].sum()
        combined = fii_total + dii_total
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                f"FII Net ({len(demo_data)}D)", 
                f"₹{fii_total:+,.0f} Cr",
                f"Avg/Day: ₹{fii_total/len(demo_data):+.0f}"
            )
        
        with col2:
            st.metric(
                f"DII Net ({len(demo_data)}D)", 
                f"₹{dii_total:+,.0f} Cr",
                f"Avg/Day: ₹{dii_total/len(demo_data):+.0f}"
            )
        
        with col3:
            st.metric(
                f"Combined ({len(demo_data)}D)", 
                f"₹{combined:+,.0f} Cr",
                f"Avg/Day: ₹{combined/len(demo_data):+.0f}"
            )
        
        # === HISTORICAL TABLE ===
        st.markdown("### 📋 Historical Data with Cash/F&O Breakdown")
        
        display_data = demo_data.copy()
        display_data['Date'] = display_data['Date'].dt.strftime('%Y-%m-%d')
        
        # Create comprehensive table
        table_cols = ['Date', 'FII_Buy', 'FII_Sell', 'FII_Net', 'FII_Cash_Est', 'FII_FO_Est',
                     'DII_Buy', 'DII_Sell', 'DII_Net', 'DII_Cash_Est', 'DII_FO_Est']
        
        table_data = display_data[table_cols].copy()
        
        # Format numbers
        for col in table_data.columns:
            if col != 'Date':
                if 'Net' in col:
                    table_data[col] = table_data[col].apply(lambda x: f"{x:+,.0f}")
                else:
                    table_data[col] = table_data[col].apply(lambda x: f"{x:,.0f}")
        
        st.dataframe(
            table_data,
            use_container_width=True,
            height=400,
            column_config={
                "Date": st.column_config.TextColumn("Date", width="small"),
                "FII_Buy": st.column_config.TextColumn("FII Buy", width="small"),
                "FII_Sell": st.column_config.TextColumn("FII Sell", width="small"),
                "FII_Net": st.column_config.TextColumn("FII Net", width="small"),
                "FII_Cash_Est": st.column_config.TextColumn("FII Cash*", width="small"),
                "FII_FO_Est": st.column_config.TextColumn("FII F&O*", width="small"),
                "DII_Buy": st.column_config.TextColumn("DII Buy", width="small"),
                "DII_Sell": st.column_config.TextColumn("DII Sell", width="small"),
                "DII_Net": st.column_config.TextColumn("DII Net", width="small"),
                "DII_Cash_Est": st.column_config.TextColumn("DII Cash*", width="small"),
                "DII_FO_Est": st.column_config.TextColumn("DII F&O*", width="small"),
            }
        )
        
        st.caption("* Cash/F&O split is estimated (FII: ~30/70, DII: ~70/30) as NSE API doesn't provide segregated data")
        
        # === INFO SECTION ===
        with st.expander("ℹ️ About This Data"):
            st.markdown("""
            **Data Source:** NSE Official API (when available)
            
            **What's Shown:**
            - **FII & DII:** Buy, Sell, and Net flows (₹ Crores)
            - **Cash/F&O Breakdown:** Estimated based on typical market patterns
              - FII typically: ~30% Cash, ~70% Futures & Options
              - DII typically: ~70% Cash, ~30% Futures & Options
            
            **How to Get Exact Cash/F&O Split:**
            - Download detailed reports from NSE Archives manually
            - Use premium data providers (Bloomberg, Reuters)
            - Parse NSE's daily equity and F&O reports separately
            
            **Data Updates:** Daily after market close (~6 PM IST)
            """)
        
        st.markdown("---")
        
    except Exception as e:
        st.error(f"❌ Error displaying FII/DII data: {e}")





# ==================== SCANNER LOGIC ====================

def run_scanner(universe_df, config, scan_date=None):
    """
    Main scanner function with configurable parameters
    config: dict with RSI_threshold, SMA_short, SMA_long, RS_period, etc.
    scan_date: Optional date for historical scan (YYYY-MM-DD), defaults to None (uses latest data)
    """
    results = []
    failed_stocks = []  # Track stocks that failed to scan
    total_stocks = len(universe_df)
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Determine data period based on scan_date
    if scan_date:
        # For historical scan, get data up to that date
        end_date = pd.to_datetime(scan_date)
        start_date = end_date - pd.Timedelta(days=365)  # 1 year before
        period_str = None  # Will use start/end dates
    else:
        # For current scan, use 1 year period
        period_str = '1y'
        start_date = None
        end_date = None
    
    # Download Nifty 50 data for RS calculation
    status_text.text("📥 Downloading Nifty 50 benchmark data...")
    try:
        if period_str:
            nifty_df = yf.download('^NSEI', period=period_str, auto_adjust=True, progress=False)
        else:
            nifty_df = yf.download('^NSEI', start=start_date, end=end_date, auto_adjust=True, progress=False)
        nifty_df = flatten_multiindex_columns(nifty_df)
    except Exception as e:
        st.error(f"❌ Failed to download Nifty data: {e}")
        return pd.DataFrame()
    
    # Scan each stock
    for idx, row in universe_df.iterrows():
        ticker = row['YF_Symbol']
        company = row['Company Name']
        industry = row.get('Industry', 'Unknown')
        
        # Periodic cleanup every 25 stocks to prevent file descriptor exhaustion
        if idx > 0 and idx % 25 == 0:
            cleanup_yfinance_connections()
            time.sleep(0.1)  # Small delay to allow resources to be released
        
        progress_bar.progress((idx + 1) / total_stocks)
        status_text.text(f"🔍 Scanning {idx + 1}/{total_stocks}: {company}")
        
        try:
            # Download stock data
            if period_str:
                stock_df = yf.download(ticker, period=period_str, auto_adjust=True, progress=False)
            else:
                stock_df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True, progress=False)
            
            if stock_df.empty:
                failed_stocks.append({'Ticker': ticker.replace('.NS', ''), 'Company': company, 'Reason': '❌ No data available'})
                continue
            
            if len(stock_df) < config['sma_long']:
                failed_stocks.append({'Ticker': ticker.replace('.NS', ''), 'Company': company, 'Reason': f'⚠️ Insufficient data ({len(stock_df)} days < {config["sma_long"]} required)'})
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
                failed_stocks.append({'Ticker': ticker.replace('.NS', ''), 'Company': company, 'Reason': '⚠️ Technical indicators unavailable'})
                continue
            
            trend_ok = current_price > sma_50 and current_price > sma_200
            momentum_ok = rsi > config['rsi_threshold']
            
            if not (trend_ok and momentum_ok):
                continue
            
            
            # Calculate RS metrics
            rs_105 = calculate_relative_strength(stock_df, nifty_df, period=config['rs_long_period'])
            rs_55 = calculate_relative_strength(stock_df, nifty_df, period=config.get('rs_mid_period', 55))
            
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
            
            if rs_55 and rs_55 > 3:
                score += 2
                tags.append("⚡ Strong RS-55")
            
            if rs_sector and rs_sector > 3:
                score += 2
                tags.append("🎯 Sector Leader")
            
            if inst_hold_pct > config['inst_threshold']:
                score += 3
                tags.append("★ Inst. Favorite")
            
            if rsi > 70:
                score += 1
                tags.append("🔥 Hot Momentum")
            
            # Calculate risk-adjusted metrics if enabled
            sharpe_ratio = None
            sortino_ratio = None
            gms_score = None
            
            if config.get('use_risk_metrics', False):
                sharpe_ratio = calculate_sharpe_ratio(
                    stock_df, 
                    period=config.get('sharpe_sortino_period', 126), 
                    risk_free_rate=config.get('risk_free_rate', 0.065)
                )
                sortino_ratio = calculate_sortino_ratio(
                    stock_df, 
                    period=config.get('sharpe_sortino_period', 126), 
                    risk_free_rate=config.get('risk_free_rate', 0.065)
                )
                gms_score = calculate_gms_score(rs_55, rs_105, sharpe_ratio, sortino_ratio)
            
            # Build result row
            result_row = {
                'Ticker': ticker.replace('.NS', ''),
                'Company': company,
                'Industry': industry,
                'Price': round(current_price, 2),
                'RSI': round(rsi, 1),
                'RS(105)': rs_105 if rs_105 else 'N/A',
                'RS(55)': rs_55 if rs_55 else 'N/A',
            }
            
            # Add risk metrics columns if enabled
            if config.get('use_risk_metrics', False):
                result_row['Sharpe'] = round(sharpe_ratio, 2) if sharpe_ratio else 'N/A'
                result_row['Sortino'] = round(sortino_ratio, 2) if sortino_ratio else 'N/A'
                result_row['GMS'] = round(gms_score, 2) if gms_score else 'N/A'
            
            result_row['RS(Sector)'] = rs_sector if rs_sector else 'N/A'
            result_row['Sector_vs_Nifty'] = sector_vs_nifty if sector_vs_nifty else 'N/A'
            result_row['Inst_Hold_%'] = round(inst_hold_pct, 1)
            result_row['Score'] = score
            result_row['Tags'] = ' | '.join(tags) if tags else '-'
            
            results.append(result_row)
            
        except Exception as e:
            # Track failed stocks with error reason
            failed_stocks.append({'Ticker': ticker.replace('.NS', ''), 'Company': company, 'Reason': f'🛑 Error: {str(e)[:50]}'})
            continue
    
    progress_bar.empty()
    status_text.empty()
    
    # Display failed stocks if any
    if failed_stocks:
        with st.expander(f"⚠️ Failed to Scan: {len(failed_stocks)} stocks (click to view)", expanded=False):
            failed_df = pd.DataFrame(failed_stocks)
            st.dataframe(failed_df, use_container_width=True, hide_index=True)
            st.caption("💡 These stocks couldn't be analyzed. Common causes: delisted, insufficient trading history, or data source issues.")
    
    if not results:
        st.warning("⚠️ No stocks passed the filters. Try relaxing the criteria.")
        return pd.DataFrame()
    
    results_df = pd.DataFrame(results)
    
    # Calculate Final Score if risk metrics are enabled
    if config.get('use_risk_metrics', False):
        results_df = calculate_final_score_ranks(results_df)
        # Sort by Final Score (higher is better), handle 'N/A' values
        results_df['_sort_key'] = pd.to_numeric(results_df['Final_Score'].replace('N/A', -1), errors='coerce')
        results_df = results_df.sort_values('_sort_key', ascending=False).drop(columns=['_sort_key']).reset_index(drop=True)
    else:
        results_df = results_df.sort_values('Score', ascending=False).reset_index(drop=True)
    
    # Final cleanup to release all connections
    cleanup_yfinance_connections()
    
    return results_df

def run_historical_backfill_fast(universe_df, config, start_date, end_date):
    """
    FAST Historical Backfill - Downloads each stock ONCE for entire period
    Reduces 4 hours → 10-15 minutes by avoiding redundant downloads
    
    Args:
        universe_df: Stock universe dataframe
        config: Scanner configuration dict
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
    
    Returns:
        dict with summary statistics
    """
    st.info("🚀 Using FAST backfill mode - downloads each stock once for entire period")
    
    # Generate list of business days in range
    date_range = pd.bdate_range(start=start_date, end=end_date)
    total_dates = len(date_range)
    
    # Filter dates that don't already exist
    dates_to_process = []
    for scan_date in date_range:
        scan_date_str = scan_date.strftime('%Y-%m-%d')
        existing = db_manager.db.get_scanner_history(
            start_date=scan_date_str,
            end_date=scan_date_str
        )
        if existing.empty:
            dates_to_process.append(scan_date_str)
    
    if not dates_to_process:
        st.success("✅ All dates already have data!")
        return {'dates_processed': 0, 'total_results_saved': 0}
    
    st.info(f"📊 Processing {len(dates_to_process)} new dates out of {total_dates} total")
    
    # ===== STEP 1: Download all stock data ONCE =====
    st.markdown("### 📥 Step 1: Downloading stock data (one-time)")
    
    download_start = pd.to_datetime(start_date) - pd.Timedelta(days=220)  # Extra for indicators
    download_end = pd.to_datetime(end_date) + pd.Timedelta(days=5)
    
    stock_data_cache = {}
    failed_stocks = []  # Track failed stock downloads
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    total_stocks = len(universe_df)
    for idx, (_, stock) in enumerate(universe_df.iterrows()):
        ticker = stock['Symbol']
        status_text.text(f"Downloading {ticker} ({idx+1}/{total_stocks})...")
        
        # Periodic cleanup every 25 stocks to prevent file descriptor exhaustion
        if idx > 0 and idx % 25 == 0:
            cleanup_yfinance_connections()
            time.sleep(0.1)  # Small delay to allow resources to be released
        
        try:
            ticker_yf = f"{ticker}.NS"
            df = yf.download(ticker_yf, start=download_start, end=download_end, progress=False)
            
            if not df.empty:
                df = flatten_multiindex_columns(df)
                df.index = pd.to_datetime(df.index)
                # Calculate indicators once
                df = calculate_technicals(df, rsi_period=14, sma_short=50, sma_long=200)
                stock_data_cache[ticker] = df
            else:
                failed_stocks.append({'Ticker': ticker, 'Company': stock.get('Company Name', 'N/A'), 'Reason': '❌ No data available'})
        except Exception as e:
            failed_stocks.append({'Ticker': ticker, 'Company': stock.get('Company Name', 'N/A'), 'Reason': f'🛑 Error: {str(e)[:50]}'})
        
        progress_bar.progress((idx + 1) / total_stocks)
    
    # Cleanup after all downloads
    cleanup_yfinance_connections()
    
    progress_bar.empty()
    status_text.empty()
    st.success(f"✅ Downloaded {len(stock_data_cache)}/{total_stocks} stocks")
    
    # Display failed stocks if any
    if failed_stocks:
        with st.expander(f"⚠️ Failed to Download: {len(failed_stocks)} stocks (click to view)", expanded=False):
            failed_df = pd.DataFrame(failed_stocks)
            st.dataframe(failed_df, use_container_width=True, hide_index=True)
            st.caption("💡 These stocks couldn't be downloaded. You may want to check them manually.")
    
    # ===== STEP 2: Extract scanner results for each date =====
    st.markdown("### 🔍 Step 2: Extracting scanner results for each date")
    st.info(f"Processing {len(dates_to_process)} dates using cached data...")
    
    total_results_saved = 0
    progress_bar = st.progress(0)
    status_text = st.empty()
    results_counter = st.empty()
    
    for date_idx, scan_date_str in enumerate(dates_to_process):
        # Update status
        status_text.markdown(f"**Date:** {scan_date_str} | **Progress:** {date_idx+1}/{len(dates_to_process)}")
        
        scan_date = pd.to_datetime(scan_date_str)
        
        # Run scanner using cached data
        results = []
        
        for ticker, df in stock_data_cache.items():
            try:
                # Find data for this specific date
                if scan_date not in df.index:
                    continue
                
                idx = df.index.get_loc(scan_date)
                if idx < 200:  # Need enough data for calculations
                    continue
                
                # Get stock info
                stock_info = universe_df[universe_df['Symbol'] == ticker].iloc[0]
                
                # Get data up to and including scan_date
                hist_data = df.iloc[:idx+1].copy()
                
                # Calculate RS scores (simplified for speed - you can enhance this)
                close_price = hist_data.iloc[-1]['Close']
                rsi = hist_data.iloc[-1]['RSI'] if pd.notna(hist_data.iloc[-1].get('RSI')) else 50
                
                # Simple RS calculation (you can make this more accurate)
                rs_105 = ((close_price - hist_data.iloc[-105]['Close']) / hist_data.iloc[-105]['Close'] * 100) if len(hist_data) >= 105 else 0
                rs_55 = ((close_price - hist_data.iloc[-55]['Close']) / hist_data.iloc[-55]['Close'] * 100) if len(hist_data) >= 55 else 0
                
                # Apply scanner filters
                supertrend_dir = hist_data.iloc[-1].get('Supertrend_Direction', 0)
                sma_50 = hist_data.iloc[-1].get('SMA_50', close_price)
                sma_200 = hist_data.iloc[-1].get('SMA_200', close_price)
                
                # Basic filters
                if supertrend_dir != 1:  # Must be bullish
                    continue
                if close_price < sma_50:  # Above 50 SMA
                    continue
                if sma_50 < sma_200:  # 50 SMA above 200 SMA
                    continue
                if rsi > 70:  # Not overbought
                    continue
                
                # Calculate score
                score = 0
                if supertrend_dir == 1: score += 2
                if close_price > sma_50: score += 1
                if close_price > sma_200: score += 1
                if sma_50 > sma_200: score += 1
                if rs_105 > config.get('rs_105_threshold', 0): score += 2
                if rs_55 > config.get('rs_55_threshold', 0): score += 2
                if rsi < 70 and rsi > 40: score += 1
                
                if score >= config.get('min_score', 7):
                    results.append({
                        'Ticker': ticker,
                        'Company': stock_info['Company Name'],
                        'Industry': stock_info.get('Industry', 'N/A'),
                        'Price': close_price,
                        'RSI': rsi,
                        'RS(105)': rs_105,
                        'RS(55)': rs_55,
                        'RS(Sector)': 0,  # Simplified
                        'Sector_vs_Nifty': 0,  # Simplified
                        'Inst_Hold_%': stock_info.get('Promoter Holding', 0),
                        'Score': score,
                        'Tags': 'Backfill'
                    })
            except:
                continue
        
        # Save results for this date
        if results:
            results_df = pd.DataFrame(results)
            rows_saved = db_manager.db.save_scanner_results(results_df, scan_date_str)
            total_results_saved += rows_saved
            results_counter.success(f"✅ Saved {len(results)} stocks for {scan_date_str} | **Total saved: {total_results_saved}**")
        else:
            results_counter.warning(f"⚠️ No stocks found for {scan_date_str}")
        
        # Update progress bar
        progress_bar.progress((date_idx + 1) / len(dates_to_process))
    
    # Final cleanup
    progress_bar.empty()
    status_text.empty()
    results_counter.empty()
    
    return {
        'dates_processed': len(dates_to_process),
        'total_results_saved': total_results_saved,
        'total_dates': total_dates  # Added for UI compatibility
    }


def run_historical_backfill(universe_df, config, start_date, end_date):
    """
    LEGACY slow backfill - kept for compatibility
    Use run_historical_backfill_fast() instead!
    """
    # Generate list of business days in range
    date_range = pd.bdate_range(start=start_date, end=end_date)
    
    total_dates = len(date_range)
    total_results_saved = 0
    dates_processed = 0
    
    # Overall progress tracking
    overall_progress = st.progress(0)
    overall_status = st.empty()
    
    for date_idx, scan_date in enumerate(date_range):
        scan_date_str = scan_date.strftime('%Y-%m-%d')
        
        overall_status.text(f"🔄 Processing {scan_date_str} ({date_idx + 1}/{total_dates})...")
        
        # Check if this date already exists in database
        existing = db_manager.db.get_scanner_history(
            start_date=scan_date_str,
            end_date=scan_date_str
        )
        
        if not existing.empty:
            overall_status.text(f"⏭️ Skipping {scan_date_str} (already exists)...")
            dates_processed += 1
            overall_progress.progress((date_idx + 1) / total_dates)
            continue
        
        # Run scanner for this historical date
        try:
            results_df = run_scanner(universe_df, config, scan_date=scan_date_str)
            
            if not results_df.empty:
                # Save to database
                rows_saved = db_manager.db.save_scanner_results(results_df, scan_date_str)
                total_results_saved += rows_saved
                dates_processed += 1
        except Exception as e:
            st.warning(f"⚠️ Error processing {scan_date_str}: {e}")
            continue
        
        # Update progress
        overall_progress.progress((date_idx + 1) / total_dates)

    
    # Clean up progress indicators
    overall_progress.empty()
    overall_status.empty()
    
    return {
        'total_dates': total_dates,
        'dates_processed': dates_processed,
        'total_results_saved': total_results_saved
    }


# ==================== SCANNER STRATEGY ANALYSIS ====================

def get_price_on_date(ticker, target_date, days_buffer=5):
    """
    Get stock price on or close to target date
    
    Args:
        ticker: Stock symbol
        target_date: Target date (string YYYY-MM-DD or datetime)
        days_buffer: Days to look back if exact date not available
    
    Returns:
        Closing price or None if not found
    """
    try:
        ticker_yf = f"{ticker}.NS" if '.NS' not in ticker else ticker
        target_dt = pd.to_datetime(target_date)
        
        # Fetch data around target date
        start = target_dt - pd.Timedelta(days=days_buffer)
        end = target_dt + pd.Timedelta(days=2)
        
        df = yf.download(ticker_yf, start=start, end=end, progress=False)
        if df.empty:
            return None
        
        df = flatten_multiindex_columns(df)
        
        # Find closest date
        df.index = pd.to_datetime(df.index)
        closest_idx = df.index.get_indexer([target_dt], method='nearest')[0]
        
        if closest_idx >= 0 and closest_idx < len(df):
            return df.iloc[closest_idx]['Close']
        return None
    except Exception as e:
        return None


def find_exit_date(ticker, entry_date, exit_strategy, hold_days=10, sma_period=21, debug=False):
    """
    Find exit date based on selected strategy
    
    Args:
        ticker: Stock symbol
        entry_date: Entry date (string YYYY-MM-DD)
        exit_strategy: 'fixed_days', 'supertrend', or 'sma_break'
        hold_days: Days to hold for fixed_days strategy
        sma_period: SMA period for sma_break strategy
        debug: If True, print debug information
    
    Returns:
        Exit date, exit price, and exit reason
    """
    try:
        ticker_yf = f"{ticker}.NS" if '.NS' not in ticker else ticker
        entry_dt = pd.to_datetime(entry_date)
        
        if exit_strategy == 'fixed_days':
            # Simple: hold for X days
            exit_date = entry_dt + pd.Timedelta(days=hold_days)
            exit_price = get_price_on_date(ticker, exit_date)
            return exit_date.strftime('%Y-%m-%d'), exit_price, f'{hold_days}D Hold'
        
        # Download data with sufficient history for indicators
        data_start = entry_dt - pd.Timedelta(days=250)  # Extra buffer for indicators
        data_end = min(entry_dt + pd.Timedelta(days=90), pd.Timestamp.now())  # Extended to 90 days
        
        if debug:
            st.write(f"📥 Downloading {ticker} from {data_start.date()} to {data_end.date()}")
        
        df = yf.download(ticker_yf, start=data_start, end=data_end, progress=False)
        
        if df.empty:
            if debug:
                st.warning(f"❌ {ticker}: No data available")
            exit_date = entry_dt + pd.Timedelta(days=10)
            exit_price = get_price_on_date(ticker, exit_date)
            return exit_date.strftime('%Y-%m-%d'), exit_price, 'No Data (10D)'
        
        df = flatten_multiindex_columns(df)
        df.index = pd.to_datetime(df.index)
        
        if debug:
            st.write(f"✅ {ticker}: Downloaded {len(df)} days of data")
        
        # Find entry point in data
        if entry_dt not in df.index:
            # Find closest date
            entry_idx = df.index.get_indexer([entry_dt], method='nearest')[0]
        else:
            entry_idx = df.index.get_loc(entry_dt)
        
        if entry_idx < 0 or entry_idx >= len(df):
            if debug:
                st.warning(f"❌ {ticker}: Entry date not in dataset")
            exit_date = entry_dt + pd.Timedelta(days=10)
            exit_price = get_price_on_date(ticker, exit_date)
            return exit_date.strftime('%Y-%m-%d'), exit_price, 'No Entry Date (10D)'
        
        if exit_strategy == 'supertrend':
            # Calculate indicators
            if debug:
                st.write(f"⚙️ {ticker}: Calculating Supertrend...")
            
            df = calculate_technicals(df, rsi_period=14, sma_short=50, sma_long=200)
            
            # Verify Supertrend exists
            if 'Supertrend_Direction' not in df.columns:
                if debug:
                    st.warning(f"❌ {ticker}: Supertrend calculation failed")
                exit_date = entry_dt + pd.Timedelta(days=10)
                exit_price = get_price_on_date(ticker, exit_date)
                return exit_date.strftime('%Y-%m-%d'), exit_price, 'ST Calc Failed (10D)'
            
            # Count valid Supertrend values after entry
            valid_st_count = 0
            for i in range(entry_idx, len(df)):
                if pd.notna(df.iloc[i]['Supertrend_Direction']):
                    valid_st_count += 1
            
            if debug:
                st.write(f"📊 {ticker}: {valid_st_count} valid ST signals after entry")
            
            # Look for Supertrend flip AFTER entry
            exit_found = False
            for i in range(entry_idx + 1, len(df)):
                if i >= len(df):
                    break
                    
                prev_dir = df.iloc[i-1]['Supertrend_Direction']
                curr_dir = df.iloc[i]['Supertrend_Direction']
                
                if pd.notna(prev_dir) and pd.notna(curr_dir):
                    # Exit on flip from bullish (1) to bearish (-1)
                    if curr_dir == -1 and prev_dir == 1:
                        exit_date = df.index[i]
                        exit_price = df.iloc[i]['Close']
                        days_to_exit = (exit_date - entry_dt).days
                        if debug:
                            st.success(f"✅ {ticker}: ST flip found on {exit_date.date()} ({days_to_exit} days)")
                        return exit_date.strftime('%Y-%m-%d'), exit_price, f'ST Flip ({days_to_exit}D)'
            
            # No flip found - use max hold period
            max_idx = min(entry_idx + 60, len(df) - 1)
            exit_date = df.index[max_idx]
            exit_price = df.iloc[max_idx]['Close']
            if debug:
                st.warning(f"⚠️ {ticker}: No ST flip, holding {(exit_date - entry_dt).days} days")
            return exit_date.strftime('%Y-%m-%d'), exit_price, f'No ST Flip ({(exit_date - entry_dt).days}D Max)'
        
        elif exit_strategy == 'sma_break':
            # Calculate SMA
            df[f'SMA_{sma_period}'] = df['Close'].rolling(window=sma_period).mean()
            
            # Look for price breaking below SMA
            for i in range(entry_idx, len(df)):
                if pd.notna(df.iloc[i][f'SMA_{sma_period}']):
                    if df.iloc[i]['Close'] < df.iloc[i][f'SMA_{sma_period}']:
                        exit_date = df.index[i]
                        exit_price = df.iloc[i]['Close']
                        days_to_exit = (exit_date - entry_dt).days
                        if debug:
                            st.success(f"✅ {ticker}: SMA break on {exit_date.date()} ({days_to_exit} days)")
                        return exit_date.strftime('%Y-%m-%d'), exit_price, f'SMA Break ({days_to_exit}D)'
            
            # No SMA break - use max hold
            max_idx = min(entry_idx + 60, len(df) - 1)
            exit_date = df.index[max_idx]
            exit_price = df.iloc[max_idx]['Close']
            if debug:
                st.warning(f"⚠️ {ticker}: No SMA break, holding {(exit_date - entry_dt).days} days")
            return exit_date.strftime('%Y-%m-%d'), exit_price, f'No SMA Break ({(exit_date - entry_dt).days}D Max)'
    
    except Exception as e:
        if debug:
            st.error(f"❌ {ticker}: Error - {str(e)}")
        # Fallback: 10-day hold
        exit_date = entry_dt + pd.Timedelta(days=10)
        exit_price = get_price_on_date(ticker, exit_date)
        return exit_date.strftime('%Y-%m-%d'), exit_price, f'Error ({str(e)[:20]}...)'


def analyze_scanner_strategy(start_date, end_date, score_threshold, exit_strategy='supertrend', hold_days=10, sma_period=21, 
                             stop_loss_pct=0, trailing_stop_pct=0, min_rs_105=0, min_rs_55=0, debug_mode=False):
    """
    Analyze scanner strategy performance by simulating trades on historical scanner results
    
    Args:
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD) 
        score_threshold: Minimum score to enter trade
        exit_strategy: 'fixed_days', 'supertrend', or 'sma_break'
        hold_days: Days to hold for fixed_days strategy
        sma_period: SMA period for sma_break strategy
        stop_loss_pct: Fixed stop-loss percentage (0 = disabled, e.g. 3.0 for 3%)
        trailing_stop_pct: Trailing stop-loss percentage (0 = disabled, e.g. 3.0 for 3%)
        min_rs_105: Minimum RS(105) value required (default 0)
        min_rs_55: Minimum RS(55) value required (default 0)
        debug_mode: If True, show detailed debugging for first 5 trades
    
    Returns:
        dict with trades list and summary metrics
    """
    # Load scanner results for date range
    results = db_manager.db.get_scanner_history(start_date=start_date, end_date=end_date)
    
    if results.empty:
        return {'trades': [], 'summary': {}}
    
    # Filter by score threshold
    results = results[results['score'] >= score_threshold].copy()
    
    if results.empty:
        return {'trades': [], 'summary': {}}
    
    # ===== OPTIMIZATION: Pre-download all stock data =====
    unique_tickers = results['ticker'].unique()
    st.info(f"📥 Pre-downloading data for {len(unique_tickers)} unique stocks... This will take 2-3 minutes.")
    
    # Calculate date range for download (need extra history for indicators)
    download_start = pd.to_datetime(start_date) - pd.Timedelta(days=250)
    download_end = min(pd.to_datetime(end_date) + pd.Timedelta(days=90), pd.Timestamp.now())
    
    # Pre-download all stock data
    stock_data_cache = {}
    failed_stocks = []  # Track failed downloads
    progress_bar = st.progress(0)
    
    for idx, ticker in enumerate(unique_tickers):
        # Periodic cleanup every 25 stocks to prevent file descriptor exhaustion
        if idx > 0 and idx % 25 == 0:
            cleanup_yfinance_connections()
            time.sleep(0.1)
        
        try:
            ticker_yf = f"{ticker}.NS"
            df = yf.download(ticker_yf, start=download_start, end=download_end, progress=False)
            
            if not df.empty:
                df = flatten_multiindex_columns(df)
                df.index = pd.to_datetime(df.index)
                # Calculate indicators once
                df = calculate_technicals(df, rsi_period=14, sma_short=50, sma_long=200)
                stock_data_cache[ticker] = df
            else:
                failed_stocks.append({'Ticker': ticker, 'Reason': '❌ No data available'})
        except Exception as e:
            failed_stocks.append({'Ticker': ticker, 'Reason': f'🛑 Error: {str(e)[:50]}'})
        
        progress_bar.progress((idx + 1) / len(unique_tickers))
    
    # Cleanup after all downloads
    cleanup_yfinance_connections()
    
    progress_bar.empty()
    st.success(f"✅ Downloaded {len(stock_data_cache)}/{len(unique_tickers)} stocks successfully")
    
    # Display failed stocks if any
    if failed_stocks:
        with st.expander(f"⚠️ Failed to Download: {len(failed_stocks)} stocks (click to view)", expanded=False):
            failed_df = pd.DataFrame(failed_stocks)
            st.dataframe(failed_df, use_container_width=True, hide_index=True)
            st.caption("💡 These stocks couldn't be fetched for backtesting.")
    
    # ===== Process trades using cached data =====
    trades = []
    ticker_last_exit = {}  # Track last exit date for re-entry logic
    debug_count = 0  # Limit debug output
    
    results_sorted = results.sort_values('scan_date')
    
    for _, row in results_sorted.iterrows():
        ticker = row['ticker']
        scan_date = row['scan_date']
        
        # Check if stock data available
        if ticker not in stock_data_cache:
            continue
        
        # Check if we can enter (re-entry logic)
        can_enter = True
        if ticker in ticker_last_exit:
            last_exit = pd.to_datetime(ticker_last_exit[ticker])
            current_scan = pd.to_datetime(scan_date)
            if current_scan <= last_exit:
                can_enter = False
        
        if not can_enter:
            continue
        
        entry_date = row['scan_date']
        entry_score = row['score']
        entry_rsi = row['rsi']
        entry_rs_105 = row['rs_105']
        entry_rs_55 = row['rs_55']
        company = row['company']
        
        # ===== RS FILTER: Only trade stocks with BOTH RS values above thresholds =====
        # Skip stocks with weak relative strength on either timeframe
        has_valid_rs105 = pd.notna(entry_rs_105) and entry_rs_105 >= min_rs_105
        has_valid_rs55 = pd.notna(entry_rs_55) and entry_rs_55 >= min_rs_55
        
        if not (has_valid_rs105 and has_valid_rs55):
            # Skip if either RS is below threshold
            continue
        
        # Get entry price from cached data
        df = stock_data_cache[ticker]
        entry_dt = pd.to_datetime(entry_date)
        
        if entry_dt not in df.index:
            entry_idx = df.index.get_indexer([entry_dt], method='nearest')[0]
        else:
            entry_idx = df.index.get_loc(entry_dt)
        
        if entry_idx < 0 or entry_idx >= len(df):
            continue
        
        entry_price = df.iloc[entry_idx]['Close']
        
        # ===== Find exit using cached data =====
        show_debug = debug_mode and debug_count < 5
        
        # ===== STOP-LOSS CHECKS (Priority: Check these FIRST) =====
        exit_found = False
        exit_date = None
        exit_price = None
        exit_reason = None
        
        # Check stop-loss day by day
        if stop_loss_pct > 0 or trailing_stop_pct > 0:
            highest_price = entry_price  # Track for trailing stop
            
            # Start from NEXT day after entry (skip entry day where price = entry_price)
            for i in range(entry_idx + 1, min(entry_idx + 90, len(df))):
                current_price = df.iloc[i]['Close']
                current_date = df.index[i]
                
                # Update highest price for trailing stop
                if current_price > highest_price:
                    highest_price = current_price
                
                # Check fixed stop-loss
                if stop_loss_pct > 0:
                    loss_pct = ((current_price - entry_price) / entry_price) * 100
                    if loss_pct <= -stop_loss_pct:  # Changed < to <= to catch exact stop level
                        exit_date = current_date
                        exit_price = current_price
                        days_held = (exit_date - entry_dt).days
                        exit_reason = f'Stop-Loss ({days_held}D)'
                        exit_found = True
                        if show_debug:
                            st.error(f"🛑 Stop-Loss hit: {loss_pct:.2f}% ≤ -{stop_loss_pct}%")
                        break
                
                # Check trailing stop-loss
                if trailing_stop_pct > 0 and not exit_found:
                    trailing_loss = ((current_price - highest_price) / highest_price) * 100
                    if trailing_loss <= -trailing_stop_pct:  # Changed < to <=
                        exit_date = current_date
                        exit_price = current_price
                        days_held = (exit_date - entry_dt).days
                        exit_reason = f'Trailing Stop ({days_held}D)'
                        exit_found = True
                        if show_debug:
                            st.warning(f"📉 Trailing Stop hit: {trailing_loss:.2f}% from peak ₹{highest_price:.2f}")
                        break
        
        # ===== If no stop-loss exit, use selected exit strategy =====
        if not exit_found:
            if exit_strategy == 'fixed_days':
                exit_idx = min(entry_idx + hold_days, len(df) - 1)
                exit_date = df.index[exit_idx]
                exit_price = df.iloc[exit_idx]['Close']
                exit_reason = f'{hold_days}D Hold'
            
            elif exit_strategy == 'supertrend':
                if show_debug:
                    st.write(f"### 🔍 Debug: {ticker} (Trade #{debug_count + 1})")
                    st.write(f"Entry: {entry_date} @ ₹{entry_price:.2f}, Score: {entry_score}")
                
                # Check if Supertrend exists
                if 'Supertrend_Direction' not in df.columns:
                    exit_idx = min(entry_idx + 10, len(df) - 1)
                    exit_date = df.index[exit_idx]
                    exit_price = df.iloc[exit_idx]['Close']
                    exit_reason = 'No ST Data (10D)'
                    if show_debug:
                        st.warning(f"❌ Supertrend column missing")
                else:
                    # Look for Supertrend flip
                    for i in range(entry_idx + 1, min(entry_idx + 90, len(df))):
                        prev_dir = df.iloc[i-1]['Supertrend_Direction']
                        curr_dir = df.iloc[i]['Supertrend_Direction']
                        
                        if pd.notna(prev_dir) and pd.notna(curr_dir):
                            if curr_dir == -1 and prev_dir == 1:
                                exit_date = df.index[i]
                                exit_price = df.iloc[i]['Close']
                                days_held = (exit_date - entry_dt).days
                                exit_reason = f'ST Flip ({days_held}D)'
                                if show_debug:
                                    st.success(f"✅ ST Flip: {exit_date.date()} @ ₹{exit_price:.2f} ({days_held} days)")
                                break
                    
                    # No flip found
                    if exit_date is None:
                        exit_idx = min(entry_idx + 60, len(df) - 1)
                        exit_date = df.index[exit_idx]
                        exit_price = df.iloc[exit_idx]['Close']
                        days_held = (exit_date - entry_dt).days
                        exit_reason = f'No ST Flip ({days_held}D)'
                        if show_debug:
                            st.warning(f"⚠️ No ST flip in 60 days, exiting @ ₹{exit_price:.2f}")
            
            elif exit_strategy == 'sma_break':
                df[f'SMA_{sma_period}'] = df['Close'].rolling(window=sma_period).mean()
                
                for i in range(entry_idx, min(entry_idx + 90, len(df))):
                    if pd.notna(df.iloc[i][f'SMA_{sma_period}']):
                        if df.iloc[i]['Close'] < df.iloc[i][f'SMA_{sma_period}']:
                            exit_date = df.index[i]
                            exit_price = df.iloc[i]['Close']
                            days_held = (exit_date - entry_dt).days
                            exit_reason = f'SMA Break ({days_held}D)'
                            break
                
                # No SMA break
                if exit_date is None:
                    exit_idx = min(entry_idx + 60, len(df) - 1)
                    exit_date = df.index[exit_idx]
                    exit_price = df.iloc[exit_idx]['Close']
                    days_held = (exit_date - entry_dt).days
                    exit_reason = f'No SMA Break ({days_held}D)'
        
        # Calculate P&L
        pnl_amount = exit_price - entry_price
        pnl_pct = (pnl_amount / entry_price) * 100
        days_held = (pd.to_datetime(exit_date) - pd.to_datetime(entry_date)).days
        
        if show_debug:
            st.write(f"**P&L:** ₹{pnl_amount:.2f} ({pnl_pct:+.2f}%)")
            st.markdown("---")
            debug_count += 1
        
        trades.append({
            'ticker': ticker,
            'company': company,
            'entry_date': entry_date,
            'entry_price': entry_price,
            'entry_score': entry_score,
            'entry_rsi': entry_rsi if pd.notna(entry_rsi) else 0,
            'entry_rs_105': entry_rs_105 if pd.notna(entry_rs_105) else 0,
            'entry_rs_55': entry_rs_55 if pd.notna(entry_rs_55) else 0,
            'exit_date': exit_date.strftime('%Y-%m-%d'),
            'exit_price': exit_price,
            'exit_reason': exit_reason,
            'pnl_amount': pnl_amount,
            'pnl_pct': pnl_pct,
            'days_held': days_held
        })
        
        # Update last exit for re-entry logic
        ticker_last_exit[ticker] = exit_date.strftime('%Y-%m-%d')
    
    # Calculate summary metrics
    if trades:
        total_trades = len(trades)
        winning_trades = sum(1 for t in trades if t['pnl_pct'] > 0)
        win_rate = (winning_trades / total_trades) * 100
        total_return_pct = sum(t['pnl_pct'] for t in trades)
        avg_return_pct = total_return_pct / total_trades
        avg_days_held = sum(t['days_held'] for t in trades) / total_trades
        
        best_trade = max(trades, key=lambda x: x['pnl_pct'])
        worst_trade = min(trades, key=lambda x: x['pnl_pct'])
        
        summary = {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': total_trades - winning_trades,
            'win_rate': win_rate,
            'total_return_pct': total_return_pct,
            'avg_return_pct': avg_return_pct,
            'avg_days_held': avg_days_held,
            'best_trade_pct': best_trade['pnl_pct'],
            'best_trade_ticker': best_trade['ticker'],
            'worst_trade_pct': worst_trade['pnl_pct'],
            'worst_trade_ticker': worst_trade['ticker']
        }
    else:
        summary = {}
    
    return {'trades': trades, 'summary': summary}


# ==================== BACKTEST LOGIC ====================

def run_backtest(ticker, duration_years, config):
    """
    Enhanced backtest: Buy when ALL scanner criteria met
    - Trend: Price > 50 SMA AND Price > 200 SMA
    - Momentum: RSI > threshold
    - RS 105: Stock vs Nifty (105 days) > threshold
    - RS 55: Stock vs Nifty (55 days) > threshold
    - Sell: Price closes below trailing Supertrend
    """
    st.subheader(f"📈 Backtesting {ticker} - Full Scanner Criteria")
    
    # Download data
    period = f"{duration_years}y"
    ticker_yf = ticker if '.NS' in ticker else f"{ticker}.NS"
    
    try:
        # Download stock data
        df = yf.download(ticker_yf, period=period, auto_adjust=True, progress=False)
        
        if df.empty:
            st.error("❌ No data available for this ticker.")
            return
        
        df = flatten_multiindex_columns(df)
        df = calculate_technicals(df, 
                                 rsi_period=config['rsi_period'], 
                                 sma_short=config['sma_short'],
                                 sma_long=config['sma_long'])
        
        # Download Nifty 50 for RS calculation
        nifty_df = yf.download('^NSEI', period=period, auto_adjust=True, progress=False)
        nifty_df = flatten_multiindex_columns(nifty_df)
        
        # Align dataframes by date (inner join - only common dates)
        common_dates = df.index.intersection(nifty_df.index)
        df = df.loc[common_dates]
        nifty_df = nifty_df.loc[common_dates]
        
        # Calculate RS metrics using date-based lookups
        df['RS_105'] = 0.0
        df['RS_55'] = 0.0
        
        rs_long_period = config.get('rs_long_period', 105)
        rs_mid_period = config.get('rs_mid_period', 55)
        
        for current_date in df.index:
            # Calculate RS 105 if enough history
            if len(df.loc[:current_date]) > rs_long_period:
                date_105_ago = df.loc[:current_date].index[-rs_long_period-1]
                
                stock_perf_105 = df.loc[current_date, 'Close'] / df.loc[date_105_ago, 'Close'] - 1
                nifty_perf_105 = nifty_df.loc[current_date, 'Close'] / nifty_df.loc[date_105_ago, 'Close'] - 1
                
                if nifty_perf_105 != -1:  # Avoid division by zero
                    df.loc[current_date, 'RS_105'] = ((1 + stock_perf_105) / (1 + nifty_perf_105) - 1) * 100
            
            # Calculate RS 55 if enough history
            if len(df.loc[:current_date]) > rs_mid_period:
                date_55_ago = df.loc[:current_date].index[-rs_mid_period-1]
                
                stock_perf_55 = df.loc[current_date, 'Close'] / df.loc[date_55_ago, 'Close'] - 1
                nifty_perf_55 = nifty_df.loc[current_date, 'Close'] / nifty_df.loc[date_55_ago, 'Close'] - 1
                
                if nifty_perf_55 != -1:  # Avoid division by zero
                    df.loc[current_date, 'RS_55'] = ((1 + stock_perf_55) / (1 + nifty_perf_55) - 1) * 100
        
        
        # Get entry mode and thresholds from config
        entry_mode = config.get('entry_mode', 'Standard')
        rs_105_threshold = config.get('rs_105_threshold', 5)
        rs_55_threshold = config.get('rs_55_threshold', 3)
        
        # Define buy signals based on entry mode
        trend_filter = (df['Close'] > df['SMA_50']) & (df['Close'] > df['SMA_200'])
        
        if entry_mode == 'Strict':
            # ALL criteria must be met
            df['Buy_Signal'] = (
                trend_filter &
                (df['RSI'] > config['rsi_threshold']) &
                (df['RS_105'] > rs_105_threshold) &
                (df['RS_55'] > rs_55_threshold)
            )
            
        elif entry_mode == 'Standard':
            # Trend + RSI + (RS105 OR RS55) - RECOMMENDED DEFAULT
            rs_filter = (df['RS_105'] > rs_105_threshold) | (df['RS_55'] > rs_55_threshold)
            df['Buy_Signal'] = (
                trend_filter &
                (df['RSI'] > config['rsi_threshold']) &
                rs_filter
            )
            
        else:  # Relaxed
            # Trend + (RSI OR any RS)
            momentum_or_rs = (df['RSI'] > config['rsi_threshold']) | (df['RS_105'] > rs_105_threshold) | (df['RS_55'] > rs_55_threshold)
            df['Buy_Signal'] = trend_filter & momentum_or_rs
        
        
        # FIXED: Proper Supertrend exit - use direction change, not price crossover
        # Exit when Supertrend direction flips from bullish (1) to bearish (-1)
        # This is a proper trailing stop that only exits on trend reversal
        df['Supertrend_Flip'] = (df['Supertrend_Direction'] == -1) & (df['Supertrend_Direction'].shift(1) == 1)
        df['Sell_Signal'] = df['Supertrend_Flip']
        
        # Simulate trades with re-entry capability
        trades = []
        position = None
        cooldown_days = config.get('reentry_cooldown', 3)
        last_exit_date = None
        
        for idx, row in df.iterrows():
            # Check cooldown period for re-entry
            can_enter = True
            if last_exit_date is not None:
                days_since_exit = (idx - last_exit_date).days
                if days_since_exit < cooldown_days:
                    can_enter = False
            
            # Entry logic
            if position is None and row['Buy_Signal'] and can_enter:
                position = {
                    'Entry_Date': idx,
                    'Entry_Price': row['Close'],
                    'Entry_RSI': row['RSI'],
                    'Entry_RS_105': row['RS_105'],
                    'Entry_RS_55': row['RS_55']
                }
            # Exit logic
            elif position is not None and row['Sell_Signal']:
                exit_price = row['Close']
                pnl_pct = ((exit_price - position['Entry_Price']) / position['Entry_Price']) * 100
                days_held = (idx - position['Entry_Date']).days
                
                trades.append({
                    'Entry_Date': position['Entry_Date'].strftime('%Y-%m-%d'),
                    'Entry_Price': round(position['Entry_Price'], 2),
                    'RSI': round(position['Entry_RSI'], 1),
                    'RS_105': round(position['Entry_RS_105'], 2),
                    'RS_55': round(position['Entry_RS_55'], 2),
                    'Exit_Date': idx.strftime('%Y-%m-%d'),
                    'Exit_Price': round(exit_price, 2),
                    'Days': days_held,
                    'PnL_%': round(pnl_pct, 2)
                })
                
                last_exit_date = idx
                position = None
        
        # Display results
        st.markdown("### 📊 Strategy Performance")
        
        # Determine strategy description based on mode
        rs_105_threshold = config.get('rs_105_threshold', 5)
        rs_55_threshold = config.get('rs_55_threshold', 3)
        
        if entry_mode == 'Strict':
            strategy_desc = f"Strict: ALL criteria (Trend + RSI>{config['rsi_threshold']} + RS105>{rs_105_threshold} + RS55>{rs_55_threshold})"
        elif entry_mode == 'Standard':
            strategy_desc = f"Standard: Trend + RSI>{config['rsi_threshold']} + (RS105>{rs_105_threshold} OR RS55>{rs_55_threshold})"
        else:
            strategy_desc = f"Relaxed: Trend + (RSI>{config['rsi_threshold']} OR RS>thresholds)"
        
        col1, col2, col3, col4 = st.columns(4)
        
        if trades:
            total_return = sum([t['PnL_%'] for t in trades])
            avg_return = total_return / len(trades)
            win_rate = len([t for t in trades if t['PnL_%'] > 0]) / len(trades) * 100
            avg_days = sum([t['Days'] for t in trades]) / len(trades)
            
            col1.metric("Trades", len(trades))
            col2.metric("Total Return", f"{round(total_return, 2)}%")
            col3.metric("Avg Return/Trade", f"{round(avg_return, 2)}%")
            col4.metric("Win Rate", f"{round(win_rate, 1)}%")
            
            st.info(f"✅ **{strategy_desc}** | Re-entry cooldown: {cooldown_days} days | Avg Days Held: {round(avg_days, 1)}")
            
            # Trade log
            st.subheader("📋 Trade Log with Entry Conditions")
            trades_df = pd.DataFrame(trades)
            st.dataframe(trades_df, use_container_width=True)
        else:
            st.warning("⚠️ No trades generated. Try: (1) Different entry mode, (2) Lower RS thresholds, (3) Longer timeframe")
            col1.metric("Trades", "0")
            col2.metric("Total Return", "0%")
        
        # Chart
        st.subheader("📊 Price vs Supertrend")
        chart_df = df[['Close', 'Supertrend']].dropna()
        st.line_chart(chart_df)
        
        # Cleanup after backtest
        cleanup_yfinance_connections()
        
    except Exception as e:
        st.error(f"❌ Backtest error: {e}")
        cleanup_yfinance_connections()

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

# ==================== PORTFOLIO BACKTEST ====================

def calculate_supertrend_custom(high, low, close, period=21, multiplier=2.5):
    """
    Calculate Supertrend with custom parameters for portfolio backtest
    """
    # ATR calculation
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    
    # Basic bands
    hl_avg = (high + low) / 2
    upper_basic_band = hl_avg + (multiplier * atr)
    lower_basic_band = hl_avg - (multiplier * atr)
    
    # Initialize final bands
    final_upper_band = pd.Series(index=close.index, dtype=float)
    final_lower_band = pd.Series(index=close.index, dtype=float)
    supertrend = pd.Series(index=close.index, dtype=float)
    direction = pd.Series(index=close.index, dtype=float)
    
    for i in range(period, len(close)):
        if i == period:
            final_upper_band.iloc[i] = upper_basic_band.iloc[i]
        else:
            if upper_basic_band.iloc[i] < final_upper_band.iloc[i-1] or close.iloc[i-1] > final_upper_band.iloc[i-1]:
                final_upper_band.iloc[i] = upper_basic_band.iloc[i]
            else:
                final_upper_band.iloc[i] = final_upper_band.iloc[i-1]
        
        if i == period:
            final_lower_band.iloc[i] = lower_basic_band.iloc[i]
        else:
            if lower_basic_band.iloc[i] > final_lower_band.iloc[i-1] or close.iloc[i-1] < final_lower_band.iloc[i-1]:
                final_lower_band.iloc[i] = lower_basic_band.iloc[i]
            else:
                final_lower_band.iloc[i] = final_lower_band.iloc[i-1]
        
        if i == period:
            if close.iloc[i] <= final_upper_band.iloc[i]:
                supertrend.iloc[i] = final_upper_band.iloc[i]
                direction.iloc[i] = -1
            else:
                supertrend.iloc[i] = final_lower_band.iloc[i]
                direction.iloc[i] = 1
        else:
            if supertrend.iloc[i-1] == final_upper_band.iloc[i-1]:
                if close.iloc[i] <= final_upper_band.iloc[i]:
                    supertrend.iloc[i] = final_upper_band.iloc[i]
                    direction.iloc[i] = -1
                else:
                    supertrend.iloc[i] = final_lower_band.iloc[i]
                    direction.iloc[i] = 1
            else:
                if close.iloc[i] >= final_lower_band.iloc[i]:
                    supertrend.iloc[i] = final_lower_band.iloc[i]
                    direction.iloc[i] = 1
                else:
                    supertrend.iloc[i] = final_upper_band.iloc[i]
                    direction.iloc[i] = -1
    
    return supertrend, direction


def run_portfolio_backtest(start_date, end_date, min_final_score=70, rebalance_days=21,
                           sl_type='supertrend', sl_pct=4.0, max_drawdown_pct=15.0,
                           starting_capital=1000000, max_positions=10):
    """
    Portfolio-level backtest based on Final Score with multiple stop-loss strategies.
    
    Args:
        start_date: Backtest start date (YYYY-MM-DD)
        end_date: Backtest end date (YYYY-MM-DD)
        min_final_score: Minimum Final Score threshold to enter position (0-100)
        rebalance_days: Days between portfolio rebalancing
        sl_type: Stop-loss type - 'supertrend', 'sma21', 'fixed'
        sl_pct: Fixed stop-loss percentage (used when sl_type='fixed')
        max_drawdown_pct: Max portfolio drawdown before exiting all positions
        starting_capital: Initial capital in ₹
        max_positions: Maximum number of positions to hold
    
    Returns:
        dict with trades list, summary metrics, and equity curve
    """
    
    # Load historical scanner results
    results = db_manager.db.get_scanner_history(start_date=start_date, end_date=end_date)
    
    if results.empty:
        return {'trades': [], 'summary': {}, 'equity_curve': [], 'error': 'No historical scanner data found for this date range.'}
    
    # Check if final_score column exists
    if 'final_score' not in results.columns:
        return {'trades': [], 'summary': {}, 'equity_curve': [], 'error': 'Final Score not available in historical data. Run scanner with risk metrics enabled.'}
    
    # Filter to get stocks with valid Final Score
    results = results[results['final_score'].notna()].copy()
    results['final_score'] = pd.to_numeric(results['final_score'], errors='coerce')
    results = results[results['final_score'] >= min_final_score]
    
    if results.empty:
        return {'trades': [], 'summary': {}, 'equity_curve': [], 'error': f'No stocks found with Final Score >= {min_final_score}'}
    
    # Get unique tickers
    unique_tickers = results['ticker'].unique()
    st.info(f"📥 Pre-downloading data for {len(unique_tickers)} stocks...")
    
    # Download all stock data
    download_start = pd.to_datetime(start_date) - pd.Timedelta(days=50)  # Extra for indicators
    download_end = pd.to_datetime(end_date) + pd.Timedelta(days=5)
    
    stock_data_cache = {}
    failed_stocks = []
    progress_bar = st.progress(0)
    
    for idx, ticker in enumerate(unique_tickers):
        if idx > 0 and idx % 25 == 0:
            cleanup_yfinance_connections()
            time.sleep(0.1)
        
        try:
            ticker_yf = f"{ticker}.NS"
            df = yf.download(ticker_yf, start=download_start, end=download_end, progress=False)
            
            if not df.empty:
                df = flatten_multiindex_columns(df)
                df.index = pd.to_datetime(df.index)
                
                # Calculate indicators based on sl_type
                if sl_type == 'supertrend':
                    st_line, st_dir = calculate_supertrend_custom(
                        df['High'], df['Low'], df['Close'], 
                        period=21, multiplier=2.5
                    )
                    df['ST_Direction'] = st_dir
                
                if sl_type == 'sma21':
                    df['SMA_21'] = df['Close'].rolling(window=21).mean()
                
                stock_data_cache[ticker] = df
            else:
                failed_stocks.append(ticker)
        except Exception as e:
            failed_stocks.append(ticker)
        
        progress_bar.progress((idx + 1) / len(unique_tickers))
    
    cleanup_yfinance_connections()
    progress_bar.empty()
    st.success(f"✅ Downloaded {len(stock_data_cache)}/{len(unique_tickers)} stocks")
    
    # ===== SIMULATION =====
    trades = []
    equity_curve = []
    
    current_capital = starting_capital
    peak_capital = starting_capital
    positions = {}  # {ticker: {entry_date, entry_price, shares, allocated}}
    
    # Get all business days in range
    all_dates = pd.bdate_range(start=start_date, end=end_date)
    
    # Track rebalance dates
    last_rebalance_date = None
    
    st.markdown("### 🔄 Running Simulation...")
    sim_progress = st.progress(0)
    
    for day_idx, current_date in enumerate(all_dates):
        current_date_str = current_date.strftime('%Y-%m-%d')
        
        # ===== CHECK MAX DRAWDOWN =====
        if current_capital < peak_capital * (1 - max_drawdown_pct / 100):
            # Exit all positions due to max drawdown
            for ticker, pos in list(positions.items()):
                if ticker in stock_data_cache:
                    df = stock_data_cache[ticker]
                    if current_date in df.index:
                        exit_price = df.loc[current_date, 'Close']
                        pnl_amount = (exit_price - pos['entry_price']) * pos['shares']
                        pnl_pct = ((exit_price - pos['entry_price']) / pos['entry_price']) * 100
                        days_held = (current_date - pd.to_datetime(pos['entry_date'])).days
                        
                        trades.append({
                            'ticker': ticker,
                            'company': pos.get('company', ''),
                            'entry_date': pos['entry_date'],
                            'entry_price': pos['entry_price'],
                            'entry_score': pos.get('entry_score', 0),
                            'allocated': pos['allocated'],
                            'shares': pos['shares'],
                            'exit_date': current_date_str,
                            'exit_price': exit_price,
                            'exit_reason': f'Max Drawdown ({max_drawdown_pct}%)',
                            'pnl_amount': pnl_amount,
                            'pnl_pct': pnl_pct,
                            'days_held': days_held
                        })
                        
                        current_capital += pos['allocated'] + pnl_amount
            
            positions = {}
            equity_curve.append({'date': current_date_str, 'equity': current_capital})
            continue
        
        # ===== CHECK STOP-LOSS FOR EACH POSITION =====
        for ticker, pos in list(positions.items()):
            if ticker not in stock_data_cache:
                continue
            
            df = stock_data_cache[ticker]
            if current_date not in df.index:
                continue
            
            current_price = df.loc[current_date, 'Close']
            should_exit = False
            exit_reason = ''
            
            # Check stop-loss based on type
            if sl_type == 'supertrend':
                if 'ST_Direction' in df.columns:
                    prev_date_idx = df.index.get_loc(current_date) - 1
                    if prev_date_idx >= 0:
                        prev_dir = df.iloc[prev_date_idx]['ST_Direction']
                        curr_dir = df.loc[current_date, 'ST_Direction']
                        if pd.notna(prev_dir) and pd.notna(curr_dir):
                            if prev_dir == 1 and curr_dir == -1:
                                should_exit = True
                                exit_reason = 'SL: SuperTrend Flip'
            
            elif sl_type == 'sma21':
                if 'SMA_21' in df.columns:
                    sma = df.loc[current_date, 'SMA_21']
                    if pd.notna(sma) and current_price < sma:
                        should_exit = True
                        exit_reason = 'SL: SMA 21 Break'
            
            elif sl_type == 'fixed':
                loss_pct = ((current_price - pos['entry_price']) / pos['entry_price']) * 100
                if loss_pct <= -sl_pct:
                    should_exit = True
                    exit_reason = f'SL: Fixed {sl_pct}%'
            
            if should_exit:
                pnl_amount = (current_price - pos['entry_price']) * pos['shares']
                pnl_pct = ((current_price - pos['entry_price']) / pos['entry_price']) * 100
                days_held = (current_date - pd.to_datetime(pos['entry_date'])).days
                
                trades.append({
                    'ticker': ticker,
                    'company': pos.get('company', ''),
                    'entry_date': pos['entry_date'],
                    'entry_price': pos['entry_price'],
                    'entry_score': pos.get('entry_score', 0),
                    'allocated': pos['allocated'],
                    'shares': pos['shares'],
                    'exit_date': current_date_str,
                    'exit_price': current_price,
                    'exit_reason': exit_reason,
                    'pnl_amount': pnl_amount,
                    'pnl_pct': pnl_pct,
                    'days_held': days_held
                })
                
                current_capital += pos['allocated'] + pnl_amount
                del positions[ticker]
        
        # ===== REBALANCING =====
        should_rebalance = False
        if last_rebalance_date is None:
            should_rebalance = True
        elif (current_date - last_rebalance_date).days >= rebalance_days:
            should_rebalance = True
        
        if should_rebalance:
            # Exit all current positions (rebalance)
            for ticker, pos in list(positions.items()):
                if ticker not in stock_data_cache:
                    continue
                
                df = stock_data_cache[ticker]
                if current_date not in df.index:
                    continue
                
                exit_price = df.loc[current_date, 'Close']
                pnl_amount = (exit_price - pos['entry_price']) * pos['shares']
                pnl_pct = ((exit_price - pos['entry_price']) / pos['entry_price']) * 100
                days_held = (current_date - pd.to_datetime(pos['entry_date'])).days
                
                trades.append({
                    'ticker': ticker,
                    'company': pos.get('company', ''),
                    'entry_date': pos['entry_date'],
                    'entry_price': pos['entry_price'],
                    'entry_score': pos.get('entry_score', 0),
                    'allocated': pos['allocated'],
                    'shares': pos['shares'],
                    'exit_date': current_date_str,
                    'exit_price': exit_price,
                    'exit_reason': 'Rebalance',
                    'pnl_amount': pnl_amount,
                    'pnl_pct': pnl_pct,
                    'days_held': days_held
                })
                
                current_capital += pos['allocated'] + pnl_amount
            
            positions = {}
            
            # Select new stocks based on current date's scanner results
            day_results = results[results['scan_date'] == current_date_str].copy()
            
            if day_results.empty:
                # Try nearby dates
                nearby_dates = results[
                    (pd.to_datetime(results['scan_date']) >= current_date - pd.Timedelta(days=3)) &
                    (pd.to_datetime(results['scan_date']) <= current_date)
                ]
                if not nearby_dates.empty:
                    day_results = nearby_dates[nearby_dates['scan_date'] == nearby_dates['scan_date'].max()]
            
            if not day_results.empty:
                # Sort by Final Score and take top N
                day_results = day_results.sort_values('final_score', ascending=False).head(max_positions)
                
                # Equal-weight allocation
                num_stocks = len(day_results)
                allocation_per_stock = current_capital / num_stocks if num_stocks > 0 else 0
                
                for _, row in day_results.iterrows():
                    ticker = row['ticker']
                    if ticker not in stock_data_cache:
                        continue
                    
                    df = stock_data_cache[ticker]
                    if current_date not in df.index:
                        continue
                    
                    entry_price = df.loc[current_date, 'Close']
                    shares = int(allocation_per_stock / entry_price) if entry_price > 0 else 0
                    
                    if shares > 0:
                        actual_allocation = shares * entry_price
                        positions[ticker] = {
                            'entry_date': current_date_str,
                            'entry_price': entry_price,
                            'shares': shares,
                            'allocated': actual_allocation,
                            'company': row.get('company', ''),
                            'entry_score': row.get('final_score', 0)
                        }
                        current_capital -= actual_allocation
            
            last_rebalance_date = current_date
        
        # Calculate current portfolio value
        portfolio_value = current_capital
        for ticker, pos in positions.items():
            if ticker in stock_data_cache:
                df = stock_data_cache[ticker]
                if current_date in df.index:
                    current_price = df.loc[current_date, 'Close']
                    portfolio_value += current_price * pos['shares']
        
        equity_curve.append({'date': current_date_str, 'equity': portfolio_value})
        peak_capital = max(peak_capital, portfolio_value)
        
        sim_progress.progress((day_idx + 1) / len(all_dates))
    
    sim_progress.empty()
    
    # ===== CLOSE REMAINING POSITIONS =====
    for ticker, pos in positions.items():
        if ticker in stock_data_cache:
            df = stock_data_cache[ticker]
            last_date = df.index[-1]
            exit_price = df.iloc[-1]['Close']
            pnl_amount = (exit_price - pos['entry_price']) * pos['shares']
            pnl_pct = ((exit_price - pos['entry_price']) / pos['entry_price']) * 100
            days_held = (last_date - pd.to_datetime(pos['entry_date'])).days
            
            trades.append({
                'ticker': ticker,
                'company': pos.get('company', ''),
                'entry_date': pos['entry_date'],
                'entry_price': pos['entry_price'],
                'entry_score': pos.get('entry_score', 0),
                'allocated': pos['allocated'],
                'shares': pos['shares'],
                'exit_date': last_date.strftime('%Y-%m-%d'),
                'exit_price': exit_price,
                'exit_reason': 'End of Backtest',
                'pnl_amount': pnl_amount,
                'pnl_pct': pnl_pct,
                'days_held': days_held
            })
    
    # ===== CALCULATE SUMMARY =====
    if trades:
        total_trades = len(trades)
        winning_trades = sum(1 for t in trades if t['pnl_pct'] > 0)
        win_rate = (winning_trades / total_trades) * 100 if total_trades > 0 else 0
        
        total_pnl = sum(t['pnl_amount'] for t in trades)
        total_return_pct = (total_pnl / starting_capital) * 100
        avg_return_pct = sum(t['pnl_pct'] for t in trades) / total_trades
        avg_days_held = sum(t['days_held'] for t in trades) / total_trades
        
        best_trade = max(trades, key=lambda x: x['pnl_pct'])
        worst_trade = min(trades, key=lambda x: x['pnl_pct'])
        
        # Max drawdown
        equity_df = pd.DataFrame(equity_curve)
        equity_df['peak'] = equity_df['equity'].cummax()
        equity_df['drawdown'] = (equity_df['equity'] - equity_df['peak']) / equity_df['peak'] * 100
        max_dd = equity_df['drawdown'].min()
        
        # Exit reason breakdown
        exit_reasons = {}
        for t in trades:
            reason = t['exit_reason']
            exit_reasons[reason] = exit_reasons.get(reason, 0) + 1
        
        summary = {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': total_trades - winning_trades,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'total_return_pct': total_return_pct,
            'avg_return_pct': avg_return_pct,
            'avg_days_held': avg_days_held,
            'best_trade_pct': best_trade['pnl_pct'],
            'best_trade_ticker': best_trade['ticker'],
            'worst_trade_pct': worst_trade['pnl_pct'],
            'worst_trade_ticker': worst_trade['ticker'],
            'max_drawdown': max_dd,
            'final_equity': equity_curve[-1]['equity'] if equity_curve else starting_capital,
            'exit_reasons': exit_reasons
        }
    else:
        summary = {}
    
    return {'trades': trades, 'summary': summary, 'equity_curve': equity_curve}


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
    rs_mid_period = st.sidebar.slider("RS Mid Period (vs Nifty)", 30, 90, 55)
    rs_short_period = st.sidebar.slider("RS Short Period (vs Sector)", 30, 90, 55)
    
    inst_threshold = st.sidebar.slider("Institutional Holding % Threshold", 5.0, 30.0, 15.0, 0.5)
    
    st.sidebar.markdown("### 🎯 Backtest Configuration")
    rs_105_threshold = st.sidebar.slider("RS 105 Threshold (Backtest)", 0, 15, 5, 1)
    rs_55_threshold = st.sidebar.slider("RS 55 Threshold (Backtest)", 0, 10, 3, 1)
    
    entry_mode = st.sidebar.radio(
        "Entry Mode",
        ["Standard", "Strict", "Relaxed"],
        index=0,
        help="Standard: Trend + RSI + (RS105 OR RS55) | Strict: ALL criteria | Relaxed: Trend + (RSI OR RS)"
    )
    
    reentry_cooldown = st.sidebar.slider("Re-entry Cooldown (Days)", 1, 10, 3, help="Days to wait before re-entering after exit")
    
    st.sidebar.markdown("### 📈 Risk-Adjusted Metrics")
    use_risk_metrics = st.sidebar.checkbox(
        "Enable Sharpe & Sortino Ratios",
        value=True,
        help="Calculate Sharpe/Sortino ratios for GMS scoring"
    )
    
    risk_free_rate = 0.065  # Default
    sharpe_sortino_period = 126  # Default
    if use_risk_metrics:
        risk_free_rate = st.sidebar.slider(
            "Risk-Free Rate (% Annual)",
            min_value=4.0, max_value=10.0, value=6.5, step=0.25,
            help="India 10Y G-Sec yield (default 6.5%)"
        ) / 100
        
        # Sharpe/Sortino period selector
        period_options = {
            "55 days (~2.5 months)": 55,
            "126 days (6 months) ✓": 126,
            "252 days (1 year)": 252
        }
        selected_period = st.sidebar.selectbox(
            "Sharpe/Sortino Period",
            options=list(period_options.keys()),
            index=1,  # Default to 126 days
            help="Number of trading days used to calculate Sharpe and Sortino ratios"
        )
        sharpe_sortino_period = period_options[selected_period]
        
        # GMS Formula Info Box
        st.sidebar.info(f"""
        📐 **GMS Formula:**
        ```
        GMS = ((RS₅₅ + RS₁₀₅) / 2) × (Sharpe + Sortino)
        ```
        
        📊 **Sharpe/Sortino Period:** {sharpe_sortino_period} days
        
        📊 **Final Score Formula:**
        ```
        Final Score = (RS55ᵣₐₙₖ × 0.25) + (RS105ᵣₐₙₖ × 0.25) 
                    + (Sortinoᵣₐₙₖ × 0.35) + (Sharpeᵣₐₙₖ × 0.15)
        ```
        *Ranks are percentile (0-100)*
        
        ---
        
        🎯 **Indian Market Targets:**
        - **Final Score:** > 80 (Top 20%)
        - **Sortino Ratio:** > 2.0 *(Essential)*
        - **Sharpe Ratio:** > 1.2
        - **RS₅₅ & RS₁₀₅:** > 0 (Outperforming Nifty)
        """)
    
    # Store config
    config = {
        'rsi_period': rsi_period,
        'rsi_threshold': rsi_threshold,
        'sma_short': sma_short,
        'sma_long': sma_long,
        'rs_long_period': rs_long_period,
        'rs_mid_period': rs_mid_period,
        'rs_short_period': rs_short_period,
        'inst_threshold': inst_threshold,
        'rs_105_threshold': rs_105_threshold,
        'rs_55_threshold': rs_55_threshold,
        'entry_mode': entry_mode,
        'reentry_cooldown': reentry_cooldown,
        'use_risk_metrics': use_risk_metrics,
        'risk_free_rate': risk_free_rate,
        'sharpe_sortino_period': sharpe_sortino_period
    }
    
    st.sidebar.markdown("---")
    st.sidebar.info("💡 **Tip:** Adjust sliders to experiment with different indicator settings!")
    
    # ==================== MARKET CONTEXT ====================
    st.markdown("## 🌍 Market Context & Indicators")
    
    col1, col2 = st.columns(2)
    
    with col1:
        display_nifty_trend()
    
    with col2:
        display_dxy_chart()
    
    display_fii_dii_data()
    
    # ==================== TABS ====================
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🔎 The Scanner", 
        "🔍 Stock Lookup", 
        "🧪 Backtest Lab", 
        "📊 Portfolio Backtest",
        "📁 Historical Reports", 
        "📊 My Positions"
    ])
    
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
        
        # Auto-save checkbox
        auto_save = st.checkbox(
            "💾 Auto-save results to database", 
            value=True,
            help="Save scan results to database for historical tracking"
        )
        
        if st.button("🚀 Run Scan", type="primary"):
            with st.spinner("🔍 Scanning Nifty 500..."):
                results_df = run_scanner(universe_df, config)
            
            if not results_df.empty:
                st.success(f"✅ Found {len(results_df)} stocks matching criteria!")
                
                # Auto-save to database if enabled
                if auto_save:
                    try:
                        scan_date = datetime.now().strftime('%Y-%m-%d')
                        rows_saved = db_manager.db.save_scanner_results(results_df, scan_date)
                        st.toast(f"💾 Saved {rows_saved} results to database!", icon="✅")
                    except Exception as e:
                        st.warning(f"⚠️ Could not save to database: {e}")
                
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
    
    # TAB 2: STOCK LOOKUP
    with tab2:
        st.header("🔍 Individual Stock Lookup")
        st.markdown("""
        Enter any stock ticker to get the **same detailed metrics** calculated by the scanner:
        - Relative Strength (RS 55, RS 105, RS Sector)
        - Risk-Adjusted Metrics (Sharpe Ratio, Sortino Ratio)
        - Grand Master Score (GMS) & Final Score
        """)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            lookup_ticker = st.text_input(
                "📌 Enter Stock Ticker (without .NS)",
                placeholder="e.g., TCS, INFY, RELIANCE, HDFCBANK",
                key="stock_lookup_ticker"
            )
        
        with col2:
            lookup_period = st.selectbox(
                "Data Period",
                ["1y", "6mo", "2y"],
                index=0,
                help="How much historical data to fetch"
            )
        
        if st.button("🔍 Analyze Stock", type="primary", key="analyze_stock_btn"):
            if not lookup_ticker:
                st.warning("⚠️ Please enter a ticker symbol")
            else:
                with st.spinner(f"📊 Analyzing {lookup_ticker.upper()}..."):
                    try:
                        ticker_yf = f"{lookup_ticker.upper().strip()}.NS"
                        
                        # Download stock data
                        stock_df = yf.download(ticker_yf, period=lookup_period, auto_adjust=True, progress=False)
                        
                        if stock_df.empty:
                            st.error(f"❌ No data found for {lookup_ticker.upper()}. Check if the ticker is valid on NSE.")
                        else:
                            stock_df = flatten_multiindex_columns(stock_df)
                            
                            # Calculate technicals
                            stock_df = calculate_technicals(stock_df, rsi_period=14, sma_short=50, sma_long=200)
                            
                            # Download Nifty for RS calculation
                            nifty_df = yf.download('^NSEI', period=lookup_period, auto_adjust=True, progress=False)
                            nifty_df = flatten_multiindex_columns(nifty_df)
                            
                            latest = stock_df.iloc[-1]
                            current_price = latest['Close']
                            rsi = latest.get('RSI', None)
                            sma_50 = latest.get('SMA_50', None)
                            sma_200 = latest.get('SMA_200', None)
                            supertrend_dir = latest.get('Supertrend_Direction', 0)
                            
                            # Calculate RS metrics
                            rs_105 = calculate_relative_strength(stock_df, nifty_df, period=105)
                            rs_55 = calculate_relative_strength(stock_df, nifty_df, period=55)
                            
                            # Calculate risk-adjusted metrics
                            sharpe = calculate_sharpe_ratio(stock_df, period=config.get('sharpe_sortino_period', 126), risk_free_rate=config.get('risk_free_rate', 0.065))
                            sortino = calculate_sortino_ratio(stock_df, period=config.get('sharpe_sortino_period', 126), risk_free_rate=config.get('risk_free_rate', 0.065))
                            gms = calculate_gms_score(rs_55, rs_105, sharpe, sortino)
                            
                            # Try to get sector RS
                            rs_sector = None
                            try:
                                # Get industry from universe
                                stock_info = universe_df[universe_df['Symbol'] == lookup_ticker.upper().strip()]
                                if not stock_info.empty:
                                    industry = stock_info.iloc[0].get('Industry', 'Unknown')
                                    sector_index = get_sector_index(industry)
                                    sector_df = yf.download(sector_index, period='6mo', auto_adjust=True, progress=False)
                                    if not sector_df.empty:
                                        sector_df = flatten_multiindex_columns(sector_df)
                                        rs_sector = calculate_relative_strength(stock_df, sector_df, period=55)
                            except:
                                pass
                            
                            # ===== DISPLAY RESULTS =====
                            st.success(f"✅ Analysis complete for **{lookup_ticker.upper()}**")
                            
                            # Price & Trend Section
                            st.markdown("### 📈 Price & Trend")
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                st.metric("Current Price", f"₹{current_price:.2f}")
                            
                            with col2:
                                if rsi:
                                    rsi_status = "🟢" if rsi > 60 else ("🟡" if rsi > 40 else "🔴")
                                    st.metric("RSI (14)", f"{rsi_status} {rsi:.1f}")
                                else:
                                    st.metric("RSI (14)", "N/A")
                            
                            with col3:
                                if sma_50:
                                    above_50 = "✅" if current_price > sma_50 else "❌"
                                    st.metric("vs SMA 50", f"{above_50} {current_price - sma_50:+.2f}")
                                else:
                                    st.metric("vs SMA 50", "N/A")
                            
                            with col4:
                                if sma_200:
                                    above_200 = "✅" if current_price > sma_200 else "❌"
                                    st.metric("vs SMA 200", f"{above_200} {current_price - sma_200:+.2f}")
                                else:
                                    st.metric("vs SMA 200", "N/A")
                            
                            # Relative Strength Section
                            st.markdown("### 💪 Relative Strength (vs Nifty 50)")
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                if rs_55 is not None:
                                    rs55_emoji = "🟢" if rs_55 > 3 else ("🟡" if rs_55 > 0 else "🔴")
                                    st.metric("RS (55 days)", f"{rs55_emoji} {rs_55:.2f}%")
                                else:
                                    st.metric("RS (55 days)", "N/A")
                            
                            with col2:
                                if rs_105 is not None:
                                    rs105_emoji = "🟢" if rs_105 > 5 else ("🟡" if rs_105 > 0 else "🔴")
                                    st.metric("RS (105 days)", f"{rs105_emoji} {rs_105:.2f}%")
                                else:
                                    st.metric("RS (105 days)", "N/A")
                            
                            with col3:
                                if rs_sector is not None:
                                    rssec_emoji = "🟢" if rs_sector > 3 else ("🟡" if rs_sector > 0 else "🔴")
                                    st.metric("RS (vs Sector)", f"{rssec_emoji} {rs_sector:.2f}%")
                                else:
                                    st.metric("RS (vs Sector)", "N/A")
                            
                            # Risk-Adjusted Metrics Section
                            st.markdown("### 📊 Risk-Adjusted Metrics")
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                if sharpe is not None:
                                    sharpe_emoji = "🟢" if sharpe > 1 else ("🟡" if sharpe > 0 else "🔴")
                                    st.metric("Sharpe Ratio", f"{sharpe_emoji} {sharpe:.2f}")
                                else:
                                    st.metric("Sharpe Ratio", "N/A")
                            
                            with col2:
                                if sortino is not None:
                                    sortino_emoji = "🟢" if sortino > 1.5 else ("🟡" if sortino > 0 else "🔴")
                                    st.metric("Sortino Ratio", f"{sortino_emoji} {sortino:.2f}")
                                else:
                                    st.metric("Sortino Ratio", "N/A")
                            
                            with col3:
                                if gms is not None:
                                    gms_emoji = "🟢" if gms > 10 else ("🟡" if gms > 0 else "🔴")
                                    st.metric("GMS Score", f"{gms_emoji} {gms:.2f}")
                                else:
                                    st.metric("GMS Score", "N/A")
                            
                            # Calculate Final Score (simulated percentile based on thresholds)
                            # Real Final Score needs comparison to all stocks, so we simulate using benchmarks
                            with col4:
                                final_score = None
                                if rs_55 is not None and rs_105 is not None and sharpe is not None and sortino is not None:
                                    # Simulate percentile ranks based on typical market distributions
                                    # RS55: good stocks typically 0-15%, so normalize to 0-100
                                    rs55_score = min(100, max(0, (rs_55 + 5) * 5))  # -5% to 15% → 0 to 100
                                    rs105_score = min(100, max(0, (rs_105 + 5) * 4))  # -5% to 20% → 0 to 100
                                    sharpe_score = min(100, max(0, (sharpe + 1) * 33))  # -1 to 2 → 0 to 100
                                    sortino_score = min(100, max(0, (sortino + 1) * 25))  # -1 to 3 → 0 to 100
                                    
                                    # Apply the formula: (RS55 × 0.25) + (RS105 × 0.25) + (Sortino × 0.35) + (Sharpe × 0.15)
                                    final_score = (
                                        rs55_score * 0.25 +
                                        rs105_score * 0.25 +
                                        sortino_score * 0.35 +
                                        sharpe_score * 0.15
                                    )
                                    final_score = round(final_score, 1)
                                    
                                    fs_emoji = "🟢" if final_score > 70 else ("🟡" if final_score > 50 else "🔴")
                                    st.metric("Final Score", f"{fs_emoji} {final_score}")
                                else:
                                    st.metric("Final Score", "N/A")
                            
                            # Final Score Calculation - matches scanner scoring exactly
                            st.markdown("### 🏆 Scanner Rating")
                            
                            # Fetch institutional holdings for scoring
                            inst_hold_pct = 0
                            try:
                                ticker_obj = yf.Ticker(ticker_yf)
                                info = ticker_obj.info
                                inst_hold_pct = info.get('heldPercentInstitutions', 0) * 100
                            except:
                                pass
                            
                            # Calculate score exactly like the scanner (max 10)
                            score = 0
                            tags = []
                            
                            if rs_105 and rs_105 > 5:
                                score += 2
                                tags.append("💪 Strong RS-105")
                            
                            if rs_55 and rs_55 > 3:
                                score += 2
                                tags.append("⚡ Strong RS-55")
                            
                            if rs_sector and rs_sector > 3:
                                score += 2
                                tags.append("🎯 Sector Leader")
                            
                            if inst_hold_pct > config.get('inst_threshold', 15):
                                score += 3
                                tags.append("★ Inst. Favorite")
                            
                            if rsi and rsi > 70:
                                score += 1
                                tags.append("🔥 Hot Momentum")
                            
                            max_score = 10
                            
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                st.metric("Scanner Score", f"{score} / {max_score}")
                            
                            with col2:
                                st.metric("Inst. Holdings", f"{inst_hold_pct:.1f}%")
                            
                            with col3:
                                # Trend assessment
                                trend_score = 0
                                if current_price > sma_50 if sma_50 else False:
                                    trend_score += 1
                                if current_price > sma_200 if sma_200 else False:
                                    trend_score += 1
                                if supertrend_dir > 0:
                                    trend_score += 1
                                
                                trend_status = "🟢 BULLISH" if trend_score >= 2 else ("🟡 NEUTRAL" if trend_score == 1 else "🔴 BEARISH")
                                st.metric("Trend Status", trend_status)
                            
                            with col4:
                                # Overall recommendation
                                if score >= 7 and trend_score >= 2:
                                    recommendation = "⭐ STRONG BUY"
                                elif score >= 5 and trend_score >= 1:
                                    recommendation = "✅ CONSIDER"
                                elif score >= 3:
                                    recommendation = "🟡 WATCH"
                                else:
                                    recommendation = "⏳ WEAK"
                                
                                st.metric("Recommendation", recommendation)
                            
                            # Display tags earned
                            if tags:
                                st.markdown(f"**Tags:** {' | '.join(tags)}")
                            else:
                                st.markdown("**Tags:** *No qualifying tags*")
                            
                            # Summary Table
                            st.markdown("### 📋 Summary Table")
                            summary_data = {
                                'Metric': ['Price', 'RSI (14)', 'SMA 50', 'SMA 200', 'RS (55)', 'RS (105)', 'RS (Sector)', 'Sharpe', 'Sortino', 'GMS', 'Final Score', 'Inst. Holdings', 'Scanner Score'],
                                'Value': [
                                    f"₹{current_price:.2f}",
                                    f"{rsi:.1f}" if rsi else "N/A",
                                    f"₹{sma_50:.2f}" if sma_50 else "N/A",
                                    f"₹{sma_200:.2f}" if sma_200 else "N/A",
                                    f"{rs_55:.2f}%" if rs_55 else "N/A",
                                    f"{rs_105:.2f}%" if rs_105 else "N/A",
                                    f"{rs_sector:.2f}%" if rs_sector else "N/A",
                                    f"{sharpe:.2f}" if sharpe else "N/A",
                                    f"{sortino:.2f}" if sortino else "N/A",
                                    f"{gms:.2f}" if gms else "N/A",
                                    f"{final_score}" if final_score else "N/A",
                                    f"{inst_hold_pct:.1f}%",
                                    f"{score} / {max_score}"
                                ]
                            }
                            summary_df = pd.DataFrame(summary_data)
                            st.dataframe(summary_df, use_container_width=True, hide_index=True)
                            
                            # Cleanup after analysis
                            cleanup_yfinance_connections()
                            
                    except Exception as e:
                        st.error(f"❌ Error analyzing {lookup_ticker}: {str(e)}")
                        cleanup_yfinance_connections()
    
    # TAB 3: BACKTEST LAB (was tab2)
    with tab3:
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
    
    # TAB 4: PORTFOLIO BACKTEST (NEW)
    with tab4:
        st.header("📊 Portfolio Backtest - Score-Based Strategy")
        
        st.markdown("""
        **Simulate a complete portfolio strategy based on Final Score:**
        - 📈 **Entry:** Stocks with Final Score >= threshold
        - 🔄 **Rebalance:** Equal-weight allocation at regular intervals
        - 🛑 **Stop-Loss:** SuperTrend, SMA 21, or Fixed %
        - ⚠️ **Max Drawdown:** Exit all positions if portfolio drops too much
        """)
        
        # === DEDICATED BACKFILL FOR FINAL SCORE ===
        with st.expander("📥 Backfill Historical Data with Final Score", expanded=False):
            st.markdown("""
            **Populate scanner data with Final Score for your backtest range.**
            
            This runs the scanner with risk metrics enabled (Sharpe, Sortino, Final Score) 
            for the dates you select. Required before running portfolio backtest.
            """)
            
            col1, col2 = st.columns(2)
            
            with col1:
                bf_start = st.date_input(
                    "Backfill Start Date",
                    value=(datetime.now() - timedelta(days=60)).date(),
                    key="pf_bf_start"
                )
            
            with col2:
                bf_end = st.date_input(
                    "Backfill End Date",
                    value=datetime.now().date(),
                    key="pf_bf_end"
                )
            
            # Quick range buttons
            st.markdown("**Quick Ranges:**")
            qcol1, qcol2, qcol3, qcol4 = st.columns(4)
            with qcol1:
                if st.button("30 Days", key="pf_bf_30"):
                    st.session_state['pf_bf_start'] = (datetime.now() - timedelta(days=30)).date()
                    st.session_state['pf_bf_end'] = datetime.now().date()
            with qcol2:
                if st.button("60 Days", key="pf_bf_60"):
                    st.session_state['pf_bf_start'] = (datetime.now() - timedelta(days=60)).date()
                    st.session_state['pf_bf_end'] = datetime.now().date()
            with qcol3:
                if st.button("90 Days", key="pf_bf_90"):
                    st.session_state['pf_bf_start'] = (datetime.now() - timedelta(days=90)).date()
                    st.session_state['pf_bf_end'] = datetime.now().date()
            with qcol4:
                if st.button("180 Days", key="pf_bf_180"):
                    st.session_state['pf_bf_start'] = (datetime.now() - timedelta(days=180)).date()
                    st.session_state['pf_bf_end'] = datetime.now().date()
            
            st.markdown("---")
            
            if st.button("🔄 Run Backfill with Final Score", type="primary", key="run_pf_backfill"):
                # Force risk metrics on for this backfill
                backfill_config = config.copy()
                backfill_config['use_risk_metrics'] = True
                
                start_str = bf_start.strftime('%Y-%m-%d')
                end_str = bf_end.strftime('%Y-%m-%d')
                
                st.info(f"📊 Running backfill from {start_str} to {end_str} with Final Score enabled...")
                
                try:
                    # Use legacy backfill which calls full scanner with Sharpe/Sortino/Final Score
                    summary = run_historical_backfill(
                        universe_df=universe_df,
                        config=backfill_config,
                        start_date=start_str,
                        end_date=end_str
                    )
                    
                    if summary:
                        st.success(f"""
                        ✅ **Backfill Complete!**
                        - Dates processed: {summary.get('dates_processed', 'N/A')}
                        - Results saved: {summary.get('total_results_saved', 'N/A')}
                        
                        You can now run the Portfolio Backtest for this date range.
                        """)
                    else:
                        st.success("✅ Backfill complete!")
                except Exception as e:
                    st.error(f"❌ Backfill error: {str(e)}")
            
            st.info("💡 **Tip:** Backfill takes ~10-15 minutes for 90 days. Check the 'Historical Reports' tab to verify data.")
        
        st.markdown("---")
        
        # === CONFIGURATION ===
        st.subheader("⚙️ Backtest Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            pf_start_date = st.date_input(
                "Start Date",
                value=(datetime.now() - timedelta(days=90)).date(),
                key="pf_start_date",
                help="Backtest start date"
            )
            
            pf_min_score = st.slider(
                "Minimum Final Score",
                min_value=30, max_value=95, value=50, step=5,
                help="Only buy stocks with Final Score >= this value"
            )
            
            pf_rebalance_days = st.selectbox(
                "Rebalance Period (Days)",
                options=[7, 14, 21, 30, 60],
                index=2,
                help="How often to sell all positions and reselect stocks"
            )
            
            pf_starting_capital = st.number_input(
                "Starting Capital (₹)",
                min_value=100000, max_value=100000000, value=1000000, step=100000,
                help="Initial investment amount"
            )
        
        with col2:
            pf_end_date = st.date_input(
                "End Date",
                value=datetime.now().date(),
                key="pf_end_date",
                help="Backtest end date"
            )
            
            pf_sl_type = st.selectbox(
                "Stop-Loss Strategy",
                options=[
                    ("SuperTrend (21, 2.5)", "supertrend"),
                    ("SMA 21 Break", "sma21"),
                    ("Fixed Percentage", "fixed")
                ],
                format_func=lambda x: x[0],
                help="Exit strategy when price falls"
            )
            
            pf_sl_pct = 4.0
            if pf_sl_type[1] == "fixed":
                pf_sl_pct = st.slider(
                    "Fixed Stop-Loss %",
                    min_value=2.0, max_value=8.0, value=4.0, step=0.5,
                    help="Exit if price drops this much from entry"
                )
            
            pf_max_drawdown = st.slider(
                "Max Portfolio Drawdown %",
                min_value=5, max_value=30, value=15, step=5,
                help="Exit ALL positions if portfolio drops this much from peak"
            )
            
            pf_max_positions = st.slider(
                "Max Positions",
                min_value=5, max_value=25, value=10, step=1,
                help="Maximum number of stocks to hold at once"
            )
        
        st.markdown("---")
        
        # === RUN BUTTON ===
        if st.button("🚀 Run Portfolio Backtest", type="primary", key="run_pf_backtest"):
            start_str = pf_start_date.strftime('%Y-%m-%d')
            end_str = pf_end_date.strftime('%Y-%m-%d')
            
            with st.spinner("Running portfolio simulation..."):
                result = run_portfolio_backtest(
                    start_date=start_str,
                    end_date=end_str,
                    min_final_score=pf_min_score,
                    rebalance_days=pf_rebalance_days,
                    sl_type=pf_sl_type[1],
                    sl_pct=pf_sl_pct,
                    max_drawdown_pct=pf_max_drawdown,
                    starting_capital=pf_starting_capital,
                    max_positions=pf_max_positions
                )
            
            # === DISPLAY RESULTS ===
            if result.get('error'):
                st.error(f"❌ {result['error']}")
            elif result['summary']:
                summary = result['summary']
                
                st.markdown("### 📈 Performance Summary")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Trades", summary['total_trades'])
                    st.metric("Winning", f"{summary['winning_trades']} ({summary['win_rate']:.1f}%)")
                
                with col2:
                    total_return_color = "normal" if summary['total_return_pct'] >= 0 else "inverse"
                    st.metric(
                        "Total Return", 
                        f"₹{summary['total_pnl']:,.0f}",
                        f"{summary['total_return_pct']:+.2f}%"
                    )
                    st.metric("Final Equity", f"₹{summary['final_equity']:,.0f}")
                
                with col3:
                    st.metric("Avg Return/Trade", f"{summary['avg_return_pct']:+.2f}%")
                    st.metric("Avg Days Held", f"{summary['avg_days_held']:.1f}")
                
                with col4:
                    st.metric("Max Drawdown", f"{summary['max_drawdown']:.1f}%")
                    st.metric("Best Trade", f"{summary['best_trade_ticker']} ({summary['best_trade_pct']:+.1f}%)")
                
                st.markdown("---")
                
                # === EQUITY CURVE ===
                st.markdown("### 📊 Equity Curve")
                if result['equity_curve']:
                    equity_df = pd.DataFrame(result['equity_curve'])
                    equity_df['date'] = pd.to_datetime(equity_df['date'])
                    equity_df = equity_df.set_index('date')
                    st.line_chart(equity_df['equity'], height=300)
                
                st.markdown("---")
                
                # === EXIT REASONS BREAKDOWN ===
                st.markdown("### 🔍 Exit Reasons Breakdown")
                if summary.get('exit_reasons'):
                    reasons_df = pd.DataFrame([
                        {'Reason': k, 'Count': v, 'Percentage': f"{v/summary['total_trades']*100:.1f}%"}
                        for k, v in summary['exit_reasons'].items()
                    ])
                    reasons_df = reasons_df.sort_values('Count', ascending=False)
                    st.dataframe(reasons_df, use_container_width=True, hide_index=True)
                
                st.markdown("---")
                
                # === DETAILED TRADE LOG ===
                st.markdown("### 📋 Detailed Trade Log")
                if result['trades']:
                    trades_df = pd.DataFrame(result['trades'])
                    
                    # Format columns
                    trades_df['entry_price'] = trades_df['entry_price'].apply(lambda x: f"₹{x:.2f}")
                    trades_df['exit_price'] = trades_df['exit_price'].apply(lambda x: f"₹{x:.2f}")
                    trades_df['allocated'] = trades_df['allocated'].apply(lambda x: f"₹{x:,.0f}")
                    trades_df['pnl_amount'] = trades_df['pnl_amount'].apply(lambda x: f"₹{x:+,.0f}")
                    trades_df['pnl_pct'] = trades_df['pnl_pct'].apply(lambda x: f"{x:+.2f}%")
                    trades_df['entry_score'] = trades_df['entry_score'].apply(lambda x: f"{x:.1f}")
                    
                    # Rename columns for display
                    display_cols = {
                        'ticker': 'Ticker',
                        'company': 'Company',
                        'entry_date': 'Entry Date',
                        'entry_price': 'Entry Price',
                        'entry_score': 'Score',
                        'allocated': 'Allocated',
                        'shares': 'Shares',
                        'exit_date': 'Exit Date',
                        'exit_price': 'Exit Price',
                        'exit_reason': 'Exit Reason',
                        'pnl_amount': 'P&L ₹',
                        'pnl_pct': 'P&L %',
                        'days_held': 'Days'
                    }
                    trades_df = trades_df.rename(columns=display_cols)
                    
                    st.dataframe(
                        trades_df[[v for v in display_cols.values() if v in trades_df.columns]],
                        use_container_width=True,
                        height=400
                    )
                    
                    # Export option
                    export_df = pd.DataFrame(result['trades'])
                    csv = export_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Trade Log as CSV",
                        data=csv,
                        file_name=f"portfolio_backtest_{start_str}_{end_str}.csv",
                        mime="text/csv"
                    )
            else:
                st.warning("⚠️ No trades were generated. Try adjusting parameters or check if historical data exists.")
    
    # TAB 5: HISTORICAL REPORTS (was tab4)
    with tab5:
        st.header("📁 Historical Scanner Reports")
        
        # ===== HISTORICAL BACKFILL SECTION =====
        with st.expander("🔄 Historical Data Backfill", expanded=False):
            st.markdown("""
            **Populate database with historical scanner results**
            
            This feature runs the scanner on past dates to build up your historical database quickly.
            Select a date range and it will scan all business days in that period.
            
            ⚠️ **Note:** This can take time depending on the range (approx. 2-3 minutes per day).
            Already scanned dates will be skipped automatically.
            """)
            
            col1, col2 = st.columns(2)
            
            with col1:
                backfill_start = st.date_input(
                    "Backfill Start Date",
                    value=(datetime.now() - timedelta(days=30)).date(),
                    help="Start date for historical backfill"
                )
            
            with col2:
                backfill_end = st.date_input(
                    "Backfill End Date",
                    value=datetime.now().date(),
                    help="End date for historical backfill"
                )
            
            # Quick range buttons
            st.markdown("**Quick Ranges:**")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                if st.button("Last 7 Days"):
                    backfill_start = (datetime.now() - timedelta(days=7)).date()
                    backfill_end = datetime.now().date()
            
            with col2:
                if st.button("Last 30 Days"):
                    backfill_start = (datetime.now() - timedelta(days=30)).date()
                    backfill_end = datetime.now().date()
            
            with col3:
                if st.button("Last 3 Months"):
                    backfill_start = (datetime.now() - timedelta(days=90)).date()
                    backfill_end = datetime.now().date()
            
            with col4:
                if st.button("Last 6 Months"):
                    backfill_start = (datetime.now() - timedelta(days=180)).date()
                    backfill_end = datetime.now().date()
            
            st.markdown("---")
            
            if st.button("🔄 Run Backfill", type="primary"):
                start_str = backfill_start.strftime('%Y-%m-%d')
                end_str = backfill_end.strftime('%Y-%m-%d')
                
                # Use the SAME config as daily scanner (from sidebar)
                # This ensures backfill matches what the scanner would have found on those dates
                backfill_config = config  # Use the config from sidebar
                
                # Calculate business days
                business_days = len(pd.bdate_range(start=start_str, end=end_str))
                
                st.info(f"📅 Processing {business_days} business days from {start_str} to {end_str}")
                st.warning("⏳ This may take several minutes. Please don't navigate away...")
                
                # Run backfill
                summary = run_historical_backfill_fast(universe_df, backfill_config, start_str, end_str)
                
                # Show results
                st.success("✅ Historical backfill complete!")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Days", summary['total_dates'])
                with col2:
                    st.metric("Days Processed", summary['dates_processed'])
                with col3:
                    st.metric("Results Saved", summary['total_results_saved'])
                
                st.balloons()
        
        st.markdown("---")
        
        # ===== SCANNER STRATEGY ANALYSIS =====
        with st.expander("📊 Scanner Strategy Performance Analysis", expanded=False):
            st.markdown("""
            **Backtest your scanner strategy to measure its effectiveness**
            
            This feature simulates trading ALL stocks that appeared in your scanner results
            with different score thresholds and exit strategies. See how profitable your scanner would have been!
            
            💡 **Use this to:** Validate scanner before automation, optimize score thresholds, compare exit strategies
            """)
            
            col1, col2 = st.columns(2)
            
            with col1:
                analysis_start = st.date_input(
                    "Analysis Start Date",
                    value=(datetime.now() - timedelta(days=30)).date(),
                    min_value=datetime(2020, 1, 1).date(),  # Allow going back to 2020
                    max_value=datetime.now().date(),
                    help="Start date for strategy analysis",
                    key="analysis_start"
                )
            
            with col2:
                analysis_end = st.date_input(
                    "Analysis End Date",
                    value=datetime.now().date(),
                    min_value=datetime(2020, 1, 1).date(),  # Allow going back to 2020
                    max_value=datetime.now().date(),
                    help="End date for strategy analysis",
                    key="analysis_end"
                )
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                analysis_score = st.slider(
                    "Minimum Score Threshold",
                    min_value=4,
                    max_value=10,
                    value=8,
                    help="Only trade stocks with score ≥ this value"
                )
            
            with col2:
                analysis_exit = st.selectbox(
                    "Exit Strategy",
                    options=['supertrend', 'sma_break', 'fixed_days'],
                    format_func=lambda x: {
                        'supertrend': 'Supertrend Break (Default)',
                        'sma_break': 'Price Below SMA',
                        'fixed_days': 'Hold for X Days'
                    }[x],
                    help="How to determine when to exit trades"
                )
            
            with col3:
                if analysis_exit == 'fixed_days':
                    analysis_hold_days = st.number_input(
                        "Hold Days",
                        min_value=1,
                        max_value=60,
                        value=10,
                        help="Days to hold before exiting"
                    )
                elif analysis_exit == 'sma_break':
                    analysis_sma_period = st.number_input(
                        "SMA Period",
                        min_value=5,
                        max_value=50,
                        value=21,
                        help="Exit when price closes below this SMA"
                    )
                else:
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.caption("Exits on Supertrend flip")
            
            # ===== STOP-LOSS PARAMETERS =====
            st.markdown("**🛡️ Risk Management (Optional)**")
            col1, col2 = st.columns(2)
            
            with col1:
                stop_loss_pct = st.slider(
                    "Fixed Stop-Loss %",
                    min_value=0.0,
                    max_value=10.0,
                    value=3.0,
                    step=0.5,
                    help="Exit if loss exceeds this % (0 = disabled). Recommended: 3-4%"
                )
            
            with col2:
                trailing_stop_pct = st.slider(
                    "Trailing Stop %",
                    min_value=0.0,
                    max_value=10.0,
                    value=0.0,
                    step=0.5,
                    help="Exit if price drops this % from peak (0 = disabled). Protects profits."
                )
            
            # ===== RS THRESHOLDS =====
            st.markdown("**📈 Relative Strength Filters**")
            col1, col2 = st.columns(2)
            
            with col1:
                min_rs_105 = st.slider(
                    "Minimum RS(105)",
                    min_value=0,
                    max_value=50,
                    value=10,
                    step=5,
                    help="Only trade stocks with RS(105) ≥ this value. Higher = stronger long-term momentum."
                )
            
            with col2:
                min_rs_55 = st.slider(
                    "Minimum RS(55)",
                    min_value=0,
                    max_value=50,
                    value=10,
                    step=5,
                    help="Only trade stocks with RS(55) ≥ this value. Higher = stronger medium-term momentum."
                )
            
            st.markdown("---")
            
            if st.button("🚀 Run Strategy Analysis", type="primary"):
                start_str = analysis_start.strftime('%Y-%m-%d')
                end_str = analysis_end.strftime('%Y-%m-%d')
                
                st.info(f"📊 Analyzing scanner strategy from {start_str} to {end_str}...")
                
                # Run analysis
                hold_days = analysis_hold_days if analysis_exit == 'fixed_days' else 10
                sma_period = analysis_sma_period if analysis_exit == 'sma_break' else 21
                
                with st.spinner("Processing trades... This may take a few minutes..."):
                    analysis_result = analyze_scanner_strategy(
                        start_date=start_str,
                        end_date=end_str,
                        score_threshold=analysis_score,
                        exit_strategy=analysis_exit,
                        hold_days=hold_days,
                        sma_period=sma_period,
                        stop_loss_pct=stop_loss_pct,
                        trailing_stop_pct=trailing_stop_pct,
                        min_rs_105=min_rs_105,
                        min_rs_55=min_rs_55
                    )
                
                trades = analysis_result['trades']
                summary = analysis_result['summary']
                
                if not trades:
                    st.warning("⚠️ No trades found for the selected criteria. Try lowering the score threshold or expanding the date range.")
                else:
                    st.success(f"✅ Analysis complete! Found {len(trades)} trades.")
                    
                    # ===== SUMMARY METRICS =====
                    st.markdown("### 📈 Strategy Performance Summary")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Total Trades", summary['total_trades'])
                    
                    with col2:
                        st.metric("Win Rate", f"{summary['win_rate']:.1f}%")
                    
                    with col3:
                        st.metric("Total Return", f"{summary['total_return_pct']:+.2f}%")
                    
                    with col4:
                        st.metric("Avg Return/Trade", f"{summary['avg_return_pct']:+.2f}%")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Winning Trades", summary['winning_trades'])
                    
                    with col2:
                        st.metric("Losing Trades", summary['losing_trades'])
                    
                    with col3:
                        st.metric("Avg Days Held", f"{summary['avg_days_held']:.1f}")
                    
                    with col4:
                        exit_strategy_name = {
                            'supertrend': 'Supertrend',
                            'sma_break': f'{sma_period}-SMA',
                            'fixed_days': f'{hold_days} Days'
                        }[analysis_exit]
                        st.metric("Exit Strategy", exit_strategy_name)
                    
                    st.markdown("---")
                    
                    # ===== DETAILED TRADE LOG =====
                    st.markdown("### 📋 Detailed Trade Log")
                    
                    trades_df = pd.DataFrame(trades)
                    trades_df_display = trades_df[[
                        'ticker', 'company', 'entry_date', 'entry_price', 'entry_score',
                        'exit_date', 'exit_price', 'exit_reason', 'pnl_pct', 'days_held'
                    ]].copy()
                    
                    # Format columns
                    trades_df_display['entry_price'] = trades_df_display['entry_price'].apply(lambda x: f"₹{x:.2f}")
                    trades_df_display['exit_price'] = trades_df_display['exit_price'].apply(lambda x: f"₹{x:.2f}")
                    trades_df_display['pnl_pct'] = trades_df_display['pnl_pct'].apply(lambda x: f"{x:+.2f}%")
                    
                    trades_df_display.columns = [
                        'Ticker', 'Company', 'Entry Date', 'Entry Price', 'Entry Score',
                        'Exit Date', 'Exit Price', 'Exit Reason', 'P&L %', 'Days Held'
                    ]
                    
                    st.dataframe(
                        trades_df_display,
                        use_container_width=True,
                        height=400
                    )
                    
                    # Export
                    csv = trades_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Trade Log as CSV",
                        data=csv,
                        file_name=f"scanner_strategy_analysis_{start_str}_to_{end_str}.csv",
                        mime="text/csv"
                    )
                    
                    st.markdown("---")
                    
                    # ===== TOP/BOTTOM PERFORMERS =====
                    st.markdown("### 🏆 Top & Bottom Performers")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**🥇 Best Trades (Top 10)**")
                        best_trades = sorted(trades, key=lambda x: x['pnl_pct'], reverse=True)[:10]
                        best_df = pd.DataFrame([{
                            'Ticker': t['ticker'],
                            'P&L %': f"{t['pnl_pct']:+.2f}%",
                            'Days': t['days_held']
                        } for t in best_trades])
                        st.dataframe(best_df, use_container_width=True, height=300)
                    
                    with col2:
                        st.markdown("**📉 Worst Trades (Bottom 10)**")
                        worst_trades = sorted(trades, key=lambda x: x['pnl_pct'])[:10]
                        worst_df = pd.DataFrame([{
                            'Ticker': t['ticker'],
                            'P&L %': f"{t['pnl_pct']:+.2f}%",
                            'Days': t['days_held']
                        } for t in worst_trades])
                        st.dataframe(worst_df, use_container_width=True, height=300)
                    
                    st.markdown("---")
                    
                    # ===== THRESHOLD COMPARISON =====
                    st.markdown("### 🔍 Score Threshold Comparison")
                    st.caption("Compare different score thresholds to find the optimal entry criteria")
                    
                    if st.button("Run Threshold Comparison (≥7, ≥8, ≥9, ≥10)"):
                        comparison_results = []
                        
                        for threshold in [7, 8, 9, 10]:
                            with st.spinner(f"Testing threshold ≥{threshold}..."):
                                result = analyze_scanner_strategy(
                                    start_date=start_str,
                                    end_date=end_str,
                                    score_threshold=threshold,
                                    exit_strategy=analysis_exit,
                                    hold_days=hold_days,
                                    sma_period=sma_period
                                )
                                
                                if result['summary']:
                                    comparison_results.append({
                                        'Score Threshold': f'≥{threshold}',
                                        'Total Trades': result['summary']['total_trades'],
                                        'Win Rate %': f"{result['summary']['win_rate']:.1f}%",
                                        'Total Return %': f"{result['summary']['total_return_pct']:+.2f}%",
                                        'Avg Return %': f"{result['summary']['avg_return_pct']:+.2f}%",
                                        'Avg Days Held': f"{result['summary']['avg_days_held']:.1f}"
                                    })
                        
                        if comparison_results:
                            comparison_df = pd.DataFrame(comparison_results)
                            st.dataframe(comparison_df, use_container_width=True)
                            
                            st.info("💡 **Tip:** Higher thresholds = fewer trades but potentially higher quality. Look for the threshold with best win rate and avg return combination.")
        
        st.markdown("---")

        
        # Get database stats
        stats = db_manager.db.get_stats()
        
        if stats['total_scans'] == 0:
            st.info("📊 No historical data yet. Run the scanner with auto-save enabled to start tracking!")
        else:
            # Stats Overview
            st.markdown("### 📈 Database Overview")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Scans", stats['total_scans'])
            with col2:
                st.metric("Total Results", stats['total_scan_results'])
            with col3:
                st.metric("Open Positions", stats['open_positions'])
            with col4:
                st.metric("Closed Positions", stats['closed_positions'])
            
            st.markdown("---")
            
            # Date Range Selector
            st.markdown("### 📅 Filter by Date Range")
            
            available_dates = db_manager.db.get_scan_dates()
            
            if available_dates:
                col1, col2, col3 = st.columns([2, 2, 1])
                
                with col1:
                    start_date = st.date_input(
                        "Start Date",
                        value=pd.to_datetime(available_dates[-1]).date() if len(available_dates) > 0 else datetime.now().date(),
                        help="Select start date for historical view"
                    )
                
                with col2:
                    end_date = st.date_input(
                        "End Date",
                        value=pd.to_datetime(available_dates[0]).date() if len(available_dates) > 0 else datetime.now().date(),
                        help="Select end date for historical view"
                    )
                
                with col3:
                    st.markdown("<br>", unsafe_allow_html=True)
                    quick_filter = st.selectbox(
                        "Quick Filter",
                        ["Custom", "Last 7 Days", "Last 30 Days", "Last 3 Months"],
                        help="Quick date range selection"
                    )
                
                # Apply quick filter
                if quick_filter == "Last 7 Days":
                    start_date = (datetime.now() - timedelta(days=7)).date()
                    end_date = datetime.now().date()
                elif quick_filter == "Last 30 Days":
                    start_date = (datetime.now() - timedelta(days=30)).date()
                    end_date = datetime.now().date()
                elif quick_filter == "Last 3 Months":
                    start_date = (datetime.now() - timedelta(days=90)).date()
                    end_date = datetime.now().date()
                
                # Load Historical Data
                start_str = start_date.strftime('%Y-%m-%d')
                end_str = end_date.strftime('%Y-%m-%d')
                
                history_df = db_manager.db.get_scanner_history(
                    start_date=start_str, 
                    end_date=end_str
                )
                
                if not history_df.empty:
                    st.markdown(f"### 📋 Historical Results ({len(history_df)} records)")
                    
                    # Filter options
                    col1, col2 = st.columns([1, 1])
                    with col1:
                        min_score = st.slider("Minimum Score", 0, 10, 0)
                    with col2:
                        selected_ticker = st.selectbox(
                            "Filter by Ticker (optional)",
                            ["All"] + sorted(history_df['ticker'].unique().tolist())
                        )
                    
                    # Apply filters
                    filtered_df = history_df[history_df['score'] >= min_score]
                    if selected_ticker != "All":
                        filtered_df = filtered_df[filtered_df['ticker'] == selected_ticker]
                    
                    # Display table
                    display_df = filtered_df[['scan_date', 'ticker', 'company', 'price', 'rsi', 
                                             'rs_105', 'rs_55', 'rs_sector', 'inst_hold_pct', 
                                             'score', 'tags']].copy()
                    
                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        height=400
                    )
                    
                    # Export option
                    csv = display_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Historical Data as CSV",
                        data=csv,
                        file_name=f"scanner_history_{start_str}_to_{end_str}.csv",
                        mime="text/csv"
                    )
                    
                    st.markdown("---")
                    
                    # Stock Comparison
                    st.markdown("### 📊 Stock Metric Evolution")
                    
                    comparison_ticker = st.selectbox(
                        "Select stock to track over time",
                        sorted(history_df['ticker'].unique().tolist()),
                        help="View how a stock's metrics changed over time"
                    )
                    
                    if comparison_ticker:
                        stock_history = history_df[history_df['ticker'] == comparison_ticker].sort_values('scan_date')
                        
                        if len(stock_history) > 0:
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.markdown(f"**{comparison_ticker} - Score Trend**")
                                score_chart = stock_history[['scan_date', 'score']].set_index('scan_date')
                                st.line_chart(score_chart)
                            
                            with col2:
                                st.markdown(f"**{comparison_ticker} - RS Metrics**")
                                rs_chart = stock_history[['scan_date', 'rs_105', 'rs_55']].set_index('scan_date')
                                st.line_chart(rs_chart)
                            
                            st.markdown(f"**{comparison_ticker} - Price History**")
                            price_chart = stock_history[['scan_date', 'price']].set_index('scan_date')
                            st.line_chart(price_chart)
                    
                    st.markdown("---")
                    
                    # Statistics
                    st.markdown("### 📈 Top Performing Stocks")
                    top_stocks = db_manager.db.get_top_stocks(limit=20)
                    
                    if not top_stocks.empty:
                        st.dataframe(
                            top_stocks,
                            use_container_width=True,
                            column_config={
                                "ticker": "Ticker",
                                "company": "Company",
                                "appearances": "Times Appeared",
                                "avg_score": st.column_config.NumberColumn("Avg Score", format="%.1f"),
                                "last_seen": "Last Seen"
                            }
                        )
                else:
                    st.info(f"No results found for date range {start_str} to {end_str}")
            else:
                st.info("No historical data available. Run scanner with auto-save to start tracking!")
    
    # TAB 6: MY POSITIONS
    with tab6:
        st.header("📊 My Trading Positions")
        
        # ===== ADD NEW POSITION =====
        st.markdown("### ➕ Add New Position")
        
        with st.form("add_position_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                position_ticker = st.text_input(
                    "Ticker Symbol (without .NS)",
                    placeholder="e.g., TCS, INFY, RELIANCE",
                    help="Enter stock symbol"
                )
                
                # Auto-fill company name from universe
                company_name = ""
                if position_ticker:
                    match = universe_df[universe_df['Symbol'] == position_ticker.upper()]
                    if not match.empty:
                        company_name = match.iloc[0]['Company Name']
                
                position_company = st.text_input(
                    "Company Name",
                    value=company_name,
                    help="Auto-filled from Nifty 500, or enter manually"
                )
                
                position_entry_date = st.date_input(
                    "Entry Date",
                    value=datetime.now().date(),
                    help="Date you bought the stock"
                )
            
            with col2:
                position_entry_price = st.number_input(
                    "Entry Price (₹)",
                    min_value=0.01,
                    value=100.0,
                    step=0.01,
                    help="Price at which you bought"
                )
                
                position_quantity = st.number_input(
                    "Quantity",
                    min_value=1,
                    value=1,
                    step=1,
                    help="Number of shares"
                )
                
                position_notes = st.text_area(
                    "Notes (optional)",
                    placeholder="Trade rationale, scanner score, etc.",
                    help="Any notes about this position"
                )
            
            submitted = st.form_submit_button("➕ Add Position", type="primary")
            
            if submitted:
                if position_ticker and position_company:
                    try:
                        position_id = db_manager.db.add_position(
                            ticker=position_ticker.upper(),
                            company=position_company,
                            entry_date=position_entry_date.strftime('%Y-%m-%d'),
                            entry_price=position_entry_price,
                            quantity=position_quantity,
                            notes=position_notes
                        )
                        st.success(f"✅ Position added successfully! (ID: {position_id})")
                        st.balloons()
                    except Exception as e:
                        st.error(f"❌ Error adding position: {e}")
                else:
                    st.warning("⚠️ Please fill in Ticker and Company Name")
        
        st.markdown("---")
        
        # ===== OPEN POSITIONS =====
        st.markdown("### 💼 Open Positions")
        
        open_positions = db_manager.db.get_open_positions()
        
        if not open_positions.empty:
            # Fetch current prices and calculate P&L
            positions_with_pnl = []
            
            for _, pos in open_positions.iterrows():
                ticker_yf = f"{pos['ticker']}.NS"
                
                try:
                    # Fetch current price
                    stock_data = yf.download(ticker_yf, period='1d', progress=False)
                    if not stock_data.empty:
                        stock_data = flatten_multiindex_columns(stock_data)
                        current_price = stock_data['Close'].iloc[-1]
                    else:
                        current_price = None
                except:
                    current_price = None
                
                # Calculate P&L
                if current_price:
                    unrealized_pnl = (current_price - pos['entry_price']) * pos['quantity']
                    unrealized_pnl_pct = ((current_price - pos['entry_price']) / pos['entry_price']) * 100
                else:
                    unrealized_pnl = None
                    unrealized_pnl_pct = None
                
                # Calculate days held
                entry_date = pd.to_datetime(pos['entry_date'])
                days_held = (datetime.now() - entry_date).days
                
                positions_with_pnl.append({
                    'ID': pos['id'],
                    'Ticker': pos['ticker'],
                    'Company': pos['company'],
                    'Entry Date': pos['entry_date'],
                    'Entry Price': f"₹{pos['entry_price']:.2f}",
                    'Quantity': pos['quantity'],
                    'Current Price': f"₹{current_price:.2f}" if current_price else 'N/A',
                    'Unrealized P&L': f"₹{unrealized_pnl:,.2f}" if unrealized_pnl else 'N/A',
                    'P&L %': f"{unrealized_pnl_pct:+.2f}%" if unrealized_pnl_pct is not None else 'N/A',
                    'Days Held': days_held,
                    'Notes': pos['notes'] if pos['notes'] else '-'
                })
            
            positions_df = pd.DataFrame(positions_with_pnl)
            
            # Display table
            st.dataframe(
                positions_df,
                use_container_width=True,
                height=400
            )
            
            # Portfolio Summary
            st.markdown("#### 📈 Portfolio Summary")
            
            # Calculate totals
            valid_positions = [p for p in positions_with_pnl if p['Unrealized P&L'] != 'N/A']
            
            if valid_positions:
                total_investment = sum([
                    open_positions[open_positions['id'] == p['ID']].iloc[0]['entry_price'] * 
                    open_positions[open_positions['id'] == p['ID']].iloc[0]['quantity']
                    for p in valid_positions
                ])
                
                total_current_value = sum([
                    float(p['Current Price'].replace('₹', '').replace(',', '')) * 
                    open_positions[open_positions['id'] == p['ID']].iloc[0]['quantity']
                    for p in valid_positions
                ])
                
                total_unrealized_pnl = total_current_value - total_investment
                total_pnl_pct = (total_unrealized_pnl / total_investment) * 100 if total_investment > 0 else 0
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Positions", len(open_positions))
                
                with col2:
                    st.metric("Investment Value", f"₹{total_investment:,.2f}")
                
                with col3:
                    st.metric("Current Value", f"₹{total_current_value:,.2f}")
                
                with col4:
                    st.metric(
                        "Total P&L",
                        f"₹{total_unrealized_pnl:,.2f}",
                        f"{total_pnl_pct:+.2f}%"
                    )
            
            # Close Position Section
            st.markdown("#### 🔒 Close Position")
            
            col1, col2, col3 = st.columns([2, 2, 1])
            
            with col1:
                position_to_close = st.selectbox(
                    "Select Position to Close",
                    options=[(p['ID'], f"{p['Ticker']} - {p['Company']}") for p in positions_with_pnl],
                    format_func=lambda x: x[1]
                )
            
            with col2:
                close_price = st.number_input(
                    "Exit Price (₹)",
                    min_value=0.01,
                    value=100.0,
                    step=0.01
                )
            
            with col3:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("🔒 Close Position", type="secondary"):
                    try:
                        close_date = datetime.now().strftime('%Y-%m-%d')
                        success = db_manager.db.close_position(
                            position_id=position_to_close[0],
                            exit_date=close_date,
                            exit_price=close_price
                        )
                        if success:
                            st.success("✅ Position closed successfully!")
                            st.rerun()
                        else:
                            st.error("❌ Failed to close position")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
        
        else:
            st.info("📭 No open positions. Add your first position using the form above!")
        
        st.markdown("---")
        
        # ===== CLOSED POSITIONS =====
        st.markdown("### 📜 Closed Positions (Trade History)")
        
        # Date range filter
        col1, col2 = st.columns(2)
        with col1:
            history_start = st.date_input(
                "From Date",
                value=(datetime.now() - timedelta(days=90)).date()
            )
        with col2:
            history_end = st.date_input(
                "To Date",
                value=datetime.now().date()
            )
        
        closed_positions = db_manager.db.get_closed_positions(
            start_date=history_start.strftime('%Y-%m-%d'),
            end_date=history_end.strftime('%Y-%m-%d')
        )
        
        if not closed_positions.empty:
            # Calculate realized P&L
            closed_with_pnl = []
            
            for _, pos in closed_positions.iterrows():
                realized_pnl = (pos['exit_price'] - pos['entry_price']) * pos['quantity']
                realized_pnl_pct = ((pos['exit_price'] - pos['entry_price']) / pos['entry_price']) * 100
                
                entry_date = pd.to_datetime(pos['entry_date'])
                exit_date = pd.to_datetime(pos['exit_date'])
                days_held = (exit_date - entry_date).days
                
                closed_with_pnl.append({
                    'Ticker': pos['ticker'],
                    'Company': pos['company'],
                    'Entry Date': pos['entry_date'],
                    'Exit Date': pos['exit_date'],
                    'Entry Price': f"₹{pos['entry_price']:.2f}",
                    'Exit Price': f"₹{pos['exit_price']:.2f}",
                    'Quantity': pos['quantity'],
                    'Realized P&L': f"₹{realized_pnl:,.2f}",
                    'P&L %': f"{realized_pnl_pct:+.2f}%",
                    'Days Held': days_held,
                    'Notes': pos['notes'] if pos['notes'] else '-'
                })
            
            closed_df = pd.DataFrame(closed_with_pnl)
            
            st.dataframe(
                closed_df,
                use_container_width=True,
                height=300
            )
            
            # Trade Statistics
            st.markdown("#### 📊 Trade Statistics")
            
            total_trades = len(closed_positions)
            profitable_trades = sum([1 for p in closed_with_pnl if float(p['Realized P&L'].replace('₹', '').replace(',', '')) > 0])
            win_rate = (profitable_trades / total_trades * 100) if total_trades > 0 else 0
            
            total_realized_pnl = sum([float(p['Realized P&L'].replace('₹', '').replace(',', '')) for p in closed_with_pnl])
            avg_pnl_per_trade = total_realized_pnl / total_trades if total_trades > 0 else 0
            avg_days_held = sum([p['Days Held'] for p in closed_with_pnl]) / total_trades if total_trades > 0 else 0
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Trades", total_trades)
            
            with col2:
                st.metric("Win Rate", f"{win_rate:.1f}%")
            
            with col3:
                st.metric("Total Realized P&L", f"₹{total_realized_pnl:,.2f}")
            
            with col4:
                st.metric("Avg Days Held", f"{avg_days_held:.1f}")
            
            # Export option
            csv = closed_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Trade History as CSV",
                data=csv,
                file_name=f"trade_history_{history_start}_to_{history_end}.csv",
                mime="text/csv"
            )
        else:
            st.info("📭 No closed positions in selected date range")


if __name__ == "__main__":
    main()
