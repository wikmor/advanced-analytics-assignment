from src.data_ingestion import load_rma_returns, load_sites
from src.data_modeling import add_month_column, build_site_month_counts, add_baseline_and_zscores
from src.spike_detection import detect_spikes, summarize_spike_sites

DATA_DIR = "data"

def main():
    rma = load_rma_returns()
    sites = load_sites()

    rma_month = add_month_column(rma)
    site_month = build_site_month_counts(rma_month)
    site_month = add_baseline_and_zscores(site_month)

    spikes = detect_spikes(site_month)
    summary = summarize_spike_sites(spikes)

    # Enrich with metadata (nice for later visuals)
    summary = summary.merge(
        sites[["site_id", "region", "country", "site_type", "operator"]],
        on="site_id",
        how="left",
    )

    site_month.to_csv("outputs/rma_site_month_counts.csv", index=False)
    spikes.to_csv("outputs/rma_spike_months.csv", index=False)
    summary.to_csv("outputs/rma_spike_sites_with_metadata.csv", index=False)

if __name__ == "__main__":
    main()
