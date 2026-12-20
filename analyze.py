from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_clean(filename: str, source_tag: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / filename)
    df.columns = [
        c.strip().lower().replace(" ", "_").replace("(%)", "pct").replace(".", "_")
        for c in df.columns
    ]
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), dayfirst=True, errors="coerce")
    df["rate"] = pd.to_numeric(df["estimated_unemployment_rate_pct"], errors="coerce")
    df["region"] = df["region"].astype(str).str.strip()
    if "area" in df.columns:
        df["area"] = df["area"].astype(str).str.strip()
    if "region_1" in df.columns:
        df["zone"] = df["region_1"].astype(str).str.strip()
    df["source"] = source_tag
    return df.dropna(subset=["date", "rate"]).copy()


def main() -> None:
    df_area = load_clean("Unemployment in India.csv", "india_area")
    df_geo = load_clean("Unemployment_Rate_upto_11_2020.csv", "geo_2020")

    # 1. Rural vs Urban breakdown
    if "area" in df_area.columns:
        print("=== Rural vs Urban Summary ===")
        print(df_area.groupby("area")["rate"].agg(["count", "mean", "median", "max"]).round(2))

    # 2. Unified monthly series (prefer geo_2020 on overlapping 2020 months)
    m_area = df_area.groupby(df_area["date"].dt.to_period("M"))["rate"].mean()
    m_geo = df_geo.groupby(df_geo["date"].dt.to_period("M"))["rate"].mean()
    merged = m_geo.combine_first(m_area).sort_index()
    labels = merged.index.astype(str).tolist()

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(labels, merged.values, marker="o", linewidth=2, label="Merged Monthly Mean")
    if "2020-03" in labels and "2020-05" in labels:
        start_idx = labels.index("2020-03") - 0.5
        end_idx = labels.index("2020-05") + 0.5
        ax.axvspan(start_idx, end_idx, color="#d62728", alpha=0.15, label="COVID-19 Shock (Mar–May 2020)")
    ax.set_title("India Unemployment Rate (May 2019 – Oct 2020)")
    ax.set_ylabel("Unemployment Rate (%)")
    plt.xticks(rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "unemployment_merged_trend.png", dpi=150)
    plt.close()

    # 3. Regional geo scatter
    if {"latitude", "longitude"}.issubset(df_geo.columns):
        geo_avg = df_geo.groupby(["region", "zone", "latitude", "longitude"], as_index=False)["rate"].mean()
        fig, ax = plt.subplots(figsize=(8, 6))
        sc = ax.scatter(
            geo_avg["longitude"], geo_avg["latitude"],
            c=geo_avg["rate"], s=geo_avg["rate"] * 12, alpha=0.8
        )
        plt.colorbar(sc, ax=ax, label="Avg Unemployment Rate (%)")
        ax.set_title("Regional Unemployment (Jan–Oct 2020)")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "regional_map.png", dpi=150)
        plt.close()

    print(f"Saved charts to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()