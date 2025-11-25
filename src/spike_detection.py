import pandas as pd

MIN_RMA_COUNT = 3
Z_THRESHOLD = 3.0

def detect_spikes(site_month: pd.DataFrame) -> pd.DataFrame:
    spikes = site_month[
        (site_month["rma_count"] >= MIN_RMA_COUNT) &
        (site_month["z_score"] >= Z_THRESHOLD)
    ].copy()
    return spikes.sort_values("z_score", ascending=False)

def summarize_spike_sites(spikes: pd.DataFrame) -> pd.DataFrame:
    summary = (
        spikes.groupby("site_id")
        .agg(
            spike_months=("month", "nunique"),
            total_spike_rmas=("rma_count", "sum"),
            max_z_score=("z_score", "max"),
        )
        .reset_index()
        .sort_values("max_z_score", ascending=False)
    )
    return summary
