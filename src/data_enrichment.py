from __future__ import annotations

from typing import Tuple

import pandas as pd


def _ensure_datetime(df: pd.DataFrame, cols: list[str]) -> None:
    """
    In-place: ensure each column in cols is datetime (if it exists).
    """
    for col in cols:
        if col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = pd.to_datetime(df[col], errors="coerce")


def add_supplier_performance_features(fact_ship: pd.DataFrame) -> pd.DataFrame:
    """
    Adds supplier-level performance features to fact_shipment.

    Computes, per supplier_id (using only valid shipments):
      - supplier_total_shipments
      - supplier_delay_rate
      - supplier_avg_delay_days
      - supplier_median_transit_days
      - supplier_p90_transit_days
      - supplier_invalid_transit_rate
    """
    df = fact_ship.copy()

    if not {"supplier_id", "shipment_id", "delayed_flag", "delay_days",
            "transit_time_days", "invalid_transit_flag"}.issubset(df.columns):
        raise KeyError("fact_ship is missing required columns for supplier performance enrichment.")

    valid_mask = (
        (df["invalid_transit_flag"] == False)
        & df["transit_time_days"].notna()
    )

    perf = (
        df[valid_mask]
        .groupby("supplier_id")
        .agg(
            supplier_total_shipments=("shipment_id", "nunique"),
            supplier_delay_rate=("delayed_flag", "mean"),
            supplier_avg_delay_days=("delay_days", "mean"),
            supplier_median_transit_days=("transit_time_days", "median"),
        )
        .reset_index()
    )

    p90 = (
        df[valid_mask]
        .groupby("supplier_id")["transit_time_days"]
        .quantile(0.9)
        .rename("supplier_p90_transit_days")
        .reset_index()
    )

    perf = perf.merge(p90, on="supplier_id", how="left")

    invalid_rate = (
        df.groupby("supplier_id")["invalid_transit_flag"]
        .mean()
        .rename("supplier_invalid_transit_rate")
        .reset_index()
    )

    perf = perf.merge(invalid_rate, on="supplier_id", how="left")

    df = df.merge(perf, on="supplier_id", how="left")

    return df


def add_route_baseline_features(fact_ship: pd.DataFrame) -> pd.DataFrame:
    """
    Adds route-level baseline metrics to fact_shipment.

    Route is defined as:
      (origin_country, dest_site_region, mode)

    For each route (using only valid shipments), we compute:
      - route_median_transit_days
      - route_p90_transit_days
      - route_delay_rate
      - route_total_shipments

    Then, per shipment:
      - transit_vs_route_median_days = transit_time_days - route_median_transit_days
    """
    df = fact_ship.copy()

    required_cols = {"origin_country", "dest_site_region", "mode",
                     "invalid_transit_flag", "transit_time_days", "delayed_flag", "shipment_id"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise KeyError(f"fact_ship is missing required columns for route features: {missing}")

    df["route_key"] = (
        df["origin_country"].fillna("UNKNOWN") + "|" +
        df["dest_site_region"].fillna("UNKNOWN") + "|" +
        df["mode"].fillna("UNKNOWN")
    )

    valid_mask = (
        (df["invalid_transit_flag"] == False)
        & df["transit_time_days"].notna()
    )

    route_agg = (
        df[valid_mask]
        .groupby("route_key")
        .agg(
            route_median_transit_days=("transit_time_days", "median"),
            route_delay_rate=("delayed_flag", "mean"),
            route_total_shipments=("shipment_id", "nunique"),
        )
        .reset_index()
    )

    route_p90 = (
        df[valid_mask]
        .groupby("route_key")["transit_time_days"]
        .quantile(0.9)
        .rename("route_p90_transit_days")
        .reset_index()
    )

    route_agg = route_agg.merge(route_p90, on="route_key", how="left")

    df = df.merge(route_agg, on="route_key", how="left")

    if "route_median_transit_days" in df.columns:
        df["transit_vs_route_median_days"] = (
            df["transit_time_days"] - df["route_median_transit_days"]
        )
    else:
        df["transit_vs_route_median_days"] = pd.NA

    return df


def add_calendar_features(
    fact_po: pd.DataFrame,
    fact_ship: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Adds simple calendar features to fact_purchase_order and fact_shipment.

    For fact_po (from order_date):
      - order_year, order_month, order_dow, order_is_weekend

    For fact_ship (from ship_date):
      - ship_year, ship_month, ship_dow, ship_is_weekend
    """
    po = fact_po.copy()
    sh = fact_ship.copy()

    _ensure_datetime(po, ["order_date"])
    _ensure_datetime(sh, ["ship_date"])

    if "order_date" in po.columns:
        po["order_year"] = po["order_date"].dt.year
        po["order_month"] = po["order_date"].dt.month
        po["order_dow"] = po["order_date"].dt.dayofweek
        po["order_is_weekend"] = po["order_dow"].isin([5, 6])

    if "ship_date" in sh.columns:
        sh["ship_year"] = sh["ship_date"].dt.year
        sh["ship_month"] = sh["ship_date"].dt.month
        sh["ship_dow"] = sh["ship_date"].dt.dayofweek
        sh["ship_is_weekend"] = sh["ship_dow"].isin([5, 6])

    return po, sh


def add_static_supplier_attributes(
    fact_po: pd.DataFrame,
    fact_ship: pd.DataFrame,
    suppliers: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Joins static supplier attributes (region, country, on_time_performance, iso_certified)
    from suppliers master data into both fact_purchase_order and fact_shipment.

    Assumes:
      - suppliers has supplier_id as key
      - fact_po and fact_ship both have supplier_id
    """
    sup_cols = [
        "supplier_id",
        "region",
        "country",
        "primary_vendor",
        "on_time_performance",
        "iso_certified",
    ]
    sup_cols = [c for c in sup_cols if c in suppliers.columns]

    sup_dim = suppliers[sup_cols].rename(
        columns={
            "region": "supplier_region",
            "country": "supplier_country",
            "primary_vendor": "supplier_primary_vendor",
        }
    )

    po = fact_po.merge(sup_dim, on="supplier_id", how="left")
    sh = fact_ship.merge(sup_dim, on="supplier_id", how="left")

    return po, sh


def enrich_fact_tables(
    fact_po: pd.DataFrame,
    fact_ship: pd.DataFrame,
    suppliers: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to apply all enrichment steps in one go:

      1) Supplier performance features on fact_shipment
      2) Route baseline features on fact_shipment
      3) Calendar features on both facts
      4) Static supplier attributes on both facts

    Returns:
      enriched_fact_po, enriched_fact_ship
    """
    fact_ship_enriched = add_supplier_performance_features(fact_ship)

    fact_ship_enriched = add_route_baseline_features(fact_ship_enriched)

    fact_po_enriched, fact_ship_enriched = add_calendar_features(
        fact_po,
        fact_ship_enriched,
    )

    fact_po_enriched, fact_ship_enriched = add_static_supplier_attributes(
        fact_po_enriched,
        fact_ship_enriched,
        suppliers,
    )

    return fact_po_enriched, fact_ship_enriched
