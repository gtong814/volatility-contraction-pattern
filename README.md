# volatility-contraction-pattern

Screener for stocks in a Volatility Contraction Pattern (VCP), adapted from the original `lihkg/carlam` script into a modular Python + GitHub Actions workflow.

## Usage
```bash
pip install -r requirements.txt
python scripts/screen_vcp.py --company-csv data/companylist.csv --report-dir reports
