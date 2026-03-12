# 🚀 Running the Institutional Scanner

## ⚠️ IMPORTANT: Use Python 3.12, NOT Python 3.14

Your system has Python 3.14, but **Streamlit/Altair don't support it yet**. You must use the Python 3.12 virtual environment that's already set up.

---

## ✅ How to Run the App (3 Options)

### Option 1: Use the run script (EASIEST)
```bash
cd "/Users/nishitjain/antigravity trading"
./run.sh
```

### Option 2: Activate venv manually
```bash
cd "/Users/nishitjain/antigravity trading"
source venv/bin/activate
streamlit run main.py
```

### Option 3: Run directly with venv python
```bash
cd "/Users/nishitjain/antigravity trading"
./venv/bin/streamlit run main.py
```

---

## ❌ What NOT to Do

**DON'T run these commands** (they use Python 3.14 and will fail):
```bash
streamlit run main.py          # ❌ Uses system Python 3.14
python main.py                 # ❌ Uses system Python 3.14
python3 main.py                # ❌ Uses system Python 3.14
```

---

## 🔍 How to Verify You're Using the Right Python

After activation, check:
```bash
which python
# Should show: /Users/nishitjain/antigravity trading/venv/bin/python

python --version
# Should show: Python 3.12.x (NOT 3.14)
```

---

## 💡 Quick Test

Run this to verify the environment works:
```bash
./venv/bin/python -c "import streamlit; print('✅ Ready to go!')"
```

---

## 📝 Summary

1. Virtual environment is at: `./venv`
2. Uses Python 3.12 ✅
3. All dependencies installed ✅
4. Just run: `./run.sh` 🚀
