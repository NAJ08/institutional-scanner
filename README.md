# 📊 Simplified Institutional Scanner - Nifty 500

A powerful Streamlit-based stock scanner for the Indian Stock Market (Nifty 500) with technical analysis, institutional holdings, and backtesting capabilities.

## ✨ Features

### 🔍 Smart Search
- Search stocks by partial company name (e.g., "Tata", "Reliance")
- Instant symbol lookup with auto-completion

### 📈 Technical Scanner
**Filters:**
- **Trend:** Price > 50 SMA AND Price > 200 SMA
- **Momentum:** RSI > Configurable Threshold (default 60)
- **Relative Strength:**
  - RS(105): Stock vs Nifty 50 over 105 days
  - RS(Sector): Stock vs Sector Index over 55 days
  - Sector vs Nifty performance
- **Institutional Holdings:** Filters stocks with >15% institutional ownership

**Scoring System:**
- Stocks are scored based on multiple criteria
- Tagged with badges: "💪 Strong RS-105", "🎯 Sector Leader", "★ Inst. Favorite", "🔥 Hot Momentum"

### 🧪 Backtest Lab
- **Adjustable Duration:** 1 to 5 years
- **Strategy:**
  - Buy: RSI > Threshold AND Price > 200 SMA
  - Sell: Price closes below Supertrend(20, 2)
- **Results:** Total return, average return per trade, win rate
- **Visualizations:** Price vs Supertrend chart, trade log

### ⚙️ Fully Configurable Parameters
All indicators can be adjusted via sidebar sliders:
- RSI Period (5-30, default: 14)
- RSI Threshold (40-80, default: 60)
- Short SMA (20-100, default: 50)
- Long SMA (100-250, default: 200)
- RS Long Period (50-150, default: 105)
- RS Short Period (30-90, default: 55)
- Institutional Holding % Threshold (5-30%, default: 15%)

## 🛠️ Installation

### Prerequisites
- **Python 3.10, 3.11, or 3.12** (NOT 3.14 - compatibility issues with some dependencies)

### Option 1: Using Virtual Environment (Recommended)

```bash
# Create virtual environment with Python 3.11 or 3.12
python3.11 -m venv venv

# Activate virtual environment
source venv/bin/activate  # On Mac/Linux
# OR
venv\\Scripts\\activate  # On Windows

# Install dependencies
pip install -r requirements.txt
```

### Option 2: Using Conda

```bash
# Create conda environment with Python 3.11
conda create -n trading-scanner python=3.11

# Activate environment
conda activate trading-scanner

# Install dependencies
pip install -r requirements.txt
```

### Option 3: Direct Install (if using compatible Python version)

```bash
pip install streamlit yfinance pandas numpy requests
```

## 🚀 Usage

### Run the Application

```bash
streamlit run main.py
```

The app will automatically open in your default browser at `http://localhost:8501`

### Scanner Workflow

1. **Configure Parameters:** Adjust sliders in the sidebar to customize indicator settings
2. **Smart Search:** (Optional) Search for specific companies to backtest
3. **Run Scanner:**
   - Go to "🔎 The Scanner" tab
   - Click "🚀 Run Scan" button
   - Wait for results (progress bar shows scanning status)
   - Download results as CSV
4. **Backtest:**
   - Go to "🧪 Backtest Lab" tab
   - Enter ticker symbol (auto-filled from search if used)
   - Select backtest duration (1-5 years)
   - Click "▶️ Run Backtest"
   - View results: metrics, trade log, chart

## 📊 Data Sources

- **Stock Universe:** NSE Archives (Nifty 500 CSV)
- **Market Data:** Yahoo Finance via `yfinance`
- **Sector Indices:** CNX Auto, Bank Nifty, IT, Pharma, FMCG, Metal, Media, Realty, Energy, Infrastructure

## 🔧 Technical Implementation

### Custom Indicators
All technical indicators are implemented from scratch (no external TA libraries):
- **RSI (Relative Strength Index):** Using average gains/losses
- **SMA (Simple Moving Average):** Rolling mean calculation
- **Supertrend:** ATR-based trend following indicator

### Key Features
- **Multi-Index Flattening:** Handles yfinance batch download column issues
- **Error Handling:** Robust try/except blocks to skip problematic tickers
- **Caching:** `@st.cache_data` for faster repeated operations
- **Progress Tracking:** Real-time scanning status updates

## ⚠️ Known Issues

1. **Python 3.14 Compatibility:** Some dependencies (pyarrow) fail to build on Python 3.14. Use Python 3.10-3.12.
2. **Scanning Time:** Full Nifty 500 scan can take 10-15 minutes due to API rate limits.
3. **Data Availability:** Some stocks may have limited historical data.

## 💡 Tips for Best Results

1. **Start with Relaxed Criteria:** Lower RSI threshold and institutional holding % for more results
2. **Use Smart Search:** Test backtest strategies on well-known stocks first
3. **Experiment with Parameters:** Adjust SMA lengths and RS periods to find optimal settings
4. **Save Results:** Download scanner results as CSV for further analysis

## 📝 Answering Your Question

> "Can I make the indicators and conditions variable like I can edit them for later trial and backtest?"

**Answer: YES! Absolutely!** 

All indicators and conditions are fully configurable via the sidebar:
- **RSI:** Period and threshold
- **SMA:** Both short (50) and long (200) periods
- **RS:** Both long (105) and short (55) periods
- **Institutional Threshold:** Adjustable from 5% to 30%

These settings apply to BOTH the scanner AND backtest, so you can:
1. Experiment with different parameters in the scanner
2. Use the same customized settings for backtesting
3. Save different configurations by noting slider positions

The app recalculates everything based on your chosen parameters, making it perfect for experimentation and optimization!

## 📄 File Structure

```
antigravity trading/
├── main.py              # Single-file application
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## 🎯 Future Enhancements

- [ ] Batch backtest multiple stocks
- [ ] Export backtest results to Excel
- [ ] Add more technical indicators (MACD, Bollinger Bands)
- [ ] Portfolio optimization
- [ ] Real-time alerts

## 📧 Support

For issues or questions, please check:
1. Python version compatibility (3.10-3.12 required)
2. All dependencies installed correctly
3. Internet connection for data fetching

---

Built with ❤️ by a Senior Quantitative Developer
