from __future__ import annotations

import argparse
import glob
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import img2pdf
import matplotlib
import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd
from fpdf import FPDF
from PIL import Image
from pypdf import PdfReader, PdfWriter
import yfinance as yf

matplotlib.use("Agg")

INDEX_STYLES = {
    "VOO": "brasil",
    "QQQ": "blueskies",
    "DIA": "mike",
    "IWM": "classic",
    "FFTY": "classic",
}


def count_weekdays(report_dir: Path) -> tuple[int, dict[str, int]]:
    counts = {"Mon": 0, "Tue": 0, "Wed": 0, "Thu": 0, "Fri": 0}
    for name in glob.glob(str(report_dir / "????-??-??.pdf")):
        stem = Path(name).stem
        try:
            weekday = datetime.strptime(stem, "%Y-%m-%d").strftime("%a")
            if weekday in counts:
                counts[weekday] += 1
        except ValueError:
            continue

    order = [("Fri", -4), ("Thu", -3), ("Wed", -2), ("Tue", -1), ("Mon", 0)]
    if len(set(counts.values())) == 1:
        return -4, counts
    min_val = min(counts.values())
    for day_key, offset in order:
        if counts[day_key] == min_val:
            return offset, counts
    return -4, counts


def get_target_trade_date(report_dir: Path, lookback_weeks: int = 0) -> date:
    week_offset, counts = count_weekdays(report_dir)
    print("Weekday PDF counts:", counts)

    last_trade_day = (datetime.now() - timedelta(hours=9)).date()
    offset = (last_trade_day.weekday() + week_offset) % 7
    last_weekday = last_trade_day - timedelta(days=offset)
    target = last_weekday - timedelta(days=7 * lookback_weeks)

    for step in range(lookback_weeks, 26):
        candidate = last_weekday - timedelta(days=7 * step)
        if not (report_dir / f"{candidate}.pdf").exists():
            return candidate
    return target


def safe_close_series(df: pd.DataFrame) -> pd.Series:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    if "Adj Close" in df.columns and df["Adj Close"].notna().any():
        return df["Adj Close"].dropna()
    return df["Close"].dropna()


def download_history(ticker: str, start_date: date, end_date: date) -> pd.DataFrame:
    df = yf.download(
        ticker,
        start=start_date.isoformat(),
        end=(end_date + timedelta(days=1)).isoformat(),
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df.dropna(how="all")


def build_front_pdf(
    front_path: Path,
    stats: dict,
    stock_names: list[str],
    index_names: list[str],
    study_date: date,
) -> None:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=14)
    lines = [
        f"VCP Screener Report ({study_date})",
        f"Advance:Decline = {stats['adv']} : {stats['decl']}",
        f"Advance:Decline (Weekly) = {stats['adv_w']} : {stats['decl_w']}",
        f"Above 20-DMA: {stats['pct_20']:.3f}%",
        f"Above 50-DMA: {stats['pct_50']:.3f}%",
        f"50-DMA > 200-DMA: {stats['pct_50_200']:.3f}%",
        f"50 > 150 > 200-DMA: {stats['pct_50_150_200']:.3f}%",
        f"200-DMA Rising: {stats['pct_200_rising']:.3f}%",
        f"Index in strength: {index_names}",
        f"Stocks fit condition: {len(stock_names)}",
    ]
    for line in lines:
        pdf.cell(0, 9, text=line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.multi_cell(0, 8, text=", ".join(stock_names) if stock_names else "None")
    pdf.output(str(front_path))


def merge_pdfs(paths: list[Path], out_path: Path) -> None:
    writer = PdfWriter()
    for p in paths:
        if p.exists() and p.stat().st_size > 0:
            reader = PdfReader(str(p))
            for page in reader.pages:
                writer.add_page(page)
    with open(out_path, "wb") as f:
        writer.write(f)


def build_breadth_pdf(report_dir: Path, breadth_pdf_path: Path) -> None:
    excluded = {
        "front.pdf",
        "output_.pdf",
        "breadth.pdf",
        "FFTY.pdf",
        "SPY.pdf",
        "DIA.pdf",
        "VOO.pdf",
        "IWM.pdf",
    }
    rows = []
    for pdf_path in sorted(report_dir.glob("????-??-??.pdf")):
        if pdf_path.name in excluded:
            continue
        size = pdf_path.stat().st_size
        if size <= 0:
            continue
        dt = datetime.strptime(pdf_path.stem, "%Y-%m-%d").date() - timedelta(days=1)
        rows.append({"Date": pd.Timestamp(dt), "Breadth": math.log(size)})

    if len(rows) < 2:
        print("Not enough historical PDFs to build breadth charts.")
        return

    breadth_df = pd.DataFrame(rows).set_index("Date").sort_index()
    start_dt = breadth_df.index[0] - timedelta(days=3)
    end_dt = breadth_df.index[-1] + timedelta(days=3)

    benchmarks = [
        ("FFTY", "blue"),
        ("SPY", "green"),
        ("DIA", "black"),
        ("VOO", "orange"),
        ("IWM", "purple"),
    ]

    merged_parts: list[Path] = []
    for symbol, color in benchmarks:
        hist = download_history(symbol, start_dt.date(), end_dt.date())
        if hist.empty:
            continue
        close_s = safe_close_series(hist)
        aligned = breadth_df.join(close_s.rename(symbol), how="left").ffill()

        fig, ax1 = plt.subplots(figsize=(15, 8))
        ax1.plot(aligned.index, aligned["Breadth"], color="red", label="Breadth (log PDF bytes)")
        ax1.set_xlabel("Date", fontsize=13)
        ax1.set_ylabel("Breadth", color="red", fontsize=13)

        ax2 = ax1.twinx()
        ax2.plot(aligned.index, aligned[symbol], color=color, label=symbol)
        ax2.set_ylabel(symbol, color=color, fontsize=13)
        plt.title(f"Breadth vs {symbol}")
        plt.tight_layout()

        part_path = report_dir / f"{symbol}.pdf"
        plt.savefig(part_path)
        plt.close(fig)
        merged_parts.append(part_path)

    if merged_parts:
        merge_pdfs(merged_parts, breadth_pdf_path)
        for p in merged_parts:
            p.unlink(missing_ok=True)


def run_screener(
    company_csv: Path,
    report_dir: Path,
    min_rs_rank_title: float = 0.6831,
    max_charts: int = 80,
    min_price: float = 2.0,
    min_turnover: float = 1_500_000.0,
    force: bool = False,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = report_dir / "_tmp_charts"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    study_date = get_target_trade_date(report_dir)
    start_date = study_date - timedelta(days=365)
    out_pdf = report_dir / f"{study_date}.pdf"

    if out_pdf.exists() and not force:
        print(f"{out_pdf} already exists; skipping.")
        return

    companies = pd.read_csv(company_csv)
    if "Symbol" not in companies.columns:
        raise ValueError(f"{company_csv} must contain a 'Symbol' column.")
    stock_list = [str(s).strip() for s in companies["Symbol"].dropna().unique()]

    adv = decl = adv_w = decl_w = 0
    c_20 = c_50 = s_50_200 = s_200_200_20 = s_50_150_200 = 0
    total_evaluated = 0
    candidates: list[dict] = []

    for stock in stock_list:
        try:
            df = download_history(stock, start_date, study_date)
            close = safe_close_series(df)
            if len(close) < 200:
                continue

            total_evaluated += 1
            current_close = float(close.iloc[-1])
            prev_close = float(close.iloc[-2])
            week_close = float(close.iloc[-5]) if len(close) >= 5 else current_close

            if current_close > prev_close:
                adv += 1
            else:
                decl += 1

            if current_close > week_close:
                adv_w += 1
            else:
                decl_w += 1

            sma_20 = float(close.rolling(20).mean().iloc[-1])
            sma_50 = float(close.rolling(50).mean().iloc[-1])
            sma_150 = float(close.rolling(150).mean().iloc[-1])
            sma_200_series = close.rolling(200).mean()
            sma_200 = float(sma_200_series.iloc[-1])
            sma_200_prev = float(sma_200_series.iloc[-32]) if len(sma_200_series) >= 32 else 0.0

            if current_close > sma_20:
                c_20 += 1
            if current_close > sma_50:
                c_50 += 1
            if sma_50 > sma_200:
                s_50_200 += 1
            if sma_200 > sma_200_prev:
                s_200_200_20 += 1
            if sma_50 > sma_150 > sma_200:
                s_50_150_200 += 1

            low_52w = float(close.iloc[-260:].min())
            high_52w = float(close.iloc[-260:].max())
            vol = df["Volume"].dropna() if "Volume" in df.columns else pd.Series(dtype=float)
            turnover = float(vol.iloc[-1] * current_close) if not vol.empty else 0.0
            tr_10d = float(close.iloc[-10:-1].max() - close.iloc[-10:-1].min()) if len(close) >= 10 else np.inf

            def ret_lookback(bars: int) -> float | None:
                if len(close) <= bars:
                    return None
                base = float(close.iloc[-bars])
                return (current_close - base) / base if base else None

            r3, r6, r9, r12 = ret_lookback(63), ret_lookback(126), ret_lookback(189), ret_lookback(250)
            if None in (r3, r6, r9, r12):
                continue
            rs_rating = r3 * 40 + r6 * 20 + r9 * 20 + r12 * 20

            conditions = [
                current_close > sma_150 > sma_200,
                sma_50 > sma_200,
                sma_200 > sma_200_prev,
                sma_50 > sma_150 > sma_200,
                current_close > sma_50,
                current_close >= 1.4 * low_52w,
                current_close >= 0.75 * high_52w,
                turnover >= min_turnover,
                tr_10d < current_close * 0.08,
                current_close > min_price,
            ]
            if all(conditions):
                candidates.append(
                    {
                        "Stock": stock,
                        "RS_Rating": round(rs_rating, 4),
                        "Close": round(current_close, 2),
                        "SMA_50": round(sma_50, 2),
                        "SMA_150": round(sma_150, 2),
                        "SMA_200": round(sma_200, 2),
                        "Low_52W": round(low_52w, 2),
                        "High_52W": round(high_52w, 2),
                    }
                )
        except Exception as exc:
            print(f"Skip {stock}: {exc}")

    results_df = pd.DataFrame(candidates)
    if not results_df.empty:
        results_df["RS_Rank"] = (results_df["RS_Rating"].rank(pct=True) - 0.0167).round(4)
        results_df = results_df.sort_values("RS_Rank", ascending=False).reset_index(drop=True)
    else:
        results_df = pd.DataFrame(
            columns=["Stock", "RS_Rating", "Close", "SMA_50", "SMA_150", "SMA_200", "Low_52W", "High_52W", "RS_Rank"]
        )

    csv_out = report_dir / "stocks.csv"
    json_out = report_dir / "latest.json"
    results_df.to_csv(csv_out, index=False)

    jpg_files: list[Path] = []
    stock_names: list[str] = []
    index_names: list[str] = []

    for idx, row in results_df.head(max_charts).iterrows():
        symbol = str(row["Stock"])
        rs_rank_title = float(row["RS_Rank"])
        rs_sort_prefix = f"{round(1.0 - rs_rank_title, 3):.3f}"
        title = f"{rs_rank_title:.3f}_{symbol}"

        if symbol in INDEX_STYLES:
            style = INDEX_STYLES[symbol]
            index_names.append(symbol)
        elif rs_rank_title > min_rs_rank_title:
            style = "starsandstripes"
            stock_names.append(symbol)
        else:
            continue

        try:
            hist = download_history(symbol, start_date, study_date)
            ohlc = hist[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if ohlc.empty:
                continue
            png_path = tmp_dir / f"{rs_sort_prefix}_{symbol}_{idx}.png"
            jpg_path = tmp_dir / f"{rs_sort_prefix}_{symbol}_{idx}.jpg"

            mpf.plot(
                ohlc,
                type="candle",
                mav=(20, 50, 200),
                volume=True,
                figratio=(20, 12),
                figscale=0.61,
                style=style,
                title=title,
                savefig=dict(fname=str(png_path), dpi=100, pad_inches=0.25),
            )
            plt.close("all")

            with Image.open(png_path) as im:
                im.convert("RGB").save(jpg_path)
            png_path.unlink(missing_ok=True)
            jpg_files.append(jpg_path)
        except Exception as exc:
            print(f"Chart failed for {symbol}: {exc}")
            plt.close("all")

    jpg_files.sort(key=lambda p: p.name[:4])
    charts_pdf = report_dir / "output_.pdf"
    front_pdf = report_dir / "front.pdf"

    if jpg_files:
        with open(charts_pdf, "wb") as f:
            f.write(img2pdf.convert([str(p) for p in jpg_files]))
    else:
        FPDF().output(str(charts_pdf))

    denom = max(total_evaluated, 1)
    stats = {
        "adv": adv,
        "decl": decl,
        "adv_w": adv_w,
        "decl_w": decl_w,
        "pct_20": c_20 / denom * 100,
        "pct_50": c_50 / denom * 100,
        "pct_50_200": s_50_200 / denom * 100,
        "pct_50_150_200": s_50_150_200 / denom * 100,
        "pct_200_rising": s_200_200_20 / denom * 100,
    }
    stock_names.sort()
    build_front_pdf(front_pdf, stats, stock_names, index_names, study_date)
    merge_pdfs([front_pdf, charts_pdf], out_pdf)

    json_out.write_text(
        json.dumps(
            {
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "study_date": study_date.isoformat(),
                "filter_params": {
                    "min_price": min_price,
                    "min_turnover": min_turnover,
                    "min_rs_rank": min_rs_rank_title,
                },
                "stats": stats,
                "index_in_strength": index_names,
                "stocks": results_df.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    for p in jpg_files:
        p.unlink(missing_ok=True)
    front_pdf.unlink(missing_ok=True)
    charts_pdf.unlink(missing_ok=True)

    build_breadth_pdf(report_dir, report_dir / "breadth.pdf")
    print(f"Done. Saved {out_pdf}, {csv_out}, {json_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VCP Screener & Breadth Report Generator")
    parser.add_argument("--company-csv", type=Path, default=Path("data/companylist.csv"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--min-rs-rank", type=float, default=0.6831)
    parser.add_argument("--max-charts", type=int, default=80)
    parser.add_argument("--min-price", type=float, default=2.0)
    parser.add_argument("--min-turnover", type=float, default=1_500_000.0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_screener(
        company_csv=args.company_csv,
        report_dir=args.report_dir,
        min_rs_rank_title=args.min_rs_rank,
        max_charts=args.max_charts,
        min_price=args.min_price,
        min_turnover=args.min_turnover,
        force=args.force,
    )
