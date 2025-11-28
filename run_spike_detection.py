"""
RMA Spike Detection Pipeline

Uses purpose-built fact_rma_spike_detection for anomaly detection.
"""

import os
from src.data_modeling import build_fact_rma_spike_detection
from src.spike_detection import detect_spikes, summarize_spike_sites


def main():
    """
    Run end-to-end RMA spike detection pipeline.

    Steps:
    1. Build aggregated fact table (site-month grain with metadata)
    2. Detect spikes using z-score threshold
    3. Summarize spike sites with business metrics
    4. Save outputs for dashboard and analysis
    """
    print("Building fact table for spike detection...")
    fact_spike = build_fact_rma_spike_detection(
        include_site_metadata=True,
        include_product_metadata=False  # can enable for deeper analysis
    )

    print(f"Fact table shape: {fact_spike.shape}")
    print(f"Date range: {fact_spike['month'].min()} to {fact_spike['month'].max()}")

    print("\nDetecting spikes...")
    spikes = detect_spikes(fact_spike)
    print(f"Found {len(spikes)} spike months across {spikes['site_id'].nunique()} sites")

    print("\nSummarizing spike sites...")
    summary = summarize_spike_sites(spikes)
    print(f"Total sites with spikes: {len(summary)}")

    print("\nSaving outputs...")
    os.makedirs("outputs", exist_ok=True)
    fact_spike.to_csv("outputs/rma_site_month_counts.csv", index=False)
    spikes.to_csv("outputs/rma_spike_months.csv", index=False)
    summary.to_csv("outputs/rma_spike_sites_with_metadata.csv", index=False)

    print("\nPipeline complete!")
    print(f"  - Site-month data: outputs/rma_site_month_counts.csv")
    print(f"  - Spike months: outputs/rma_spike_months.csv")
    print(f"  - Site summary: outputs/rma_spike_sites_with_metadata.csv")


if __name__ == "__main__":
    main()
