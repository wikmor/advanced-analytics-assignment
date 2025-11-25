import pandas as pd

from .data_ingestion import (
    load_purchase_orders,
    load_shipments,
    load_transit_events,
    load_sites,
    load_rma_returns,
)


def add_month_column(df_rma: pd.DataFrame) -> pd.DataFrame:
    """
    Add 'month' column to RMA returns DataFrame for easier time-based analysis.
    """
    df_rma = df_rma.copy()
    df_rma["month"] = df_rma["rma_date"].dt.to_period("M")
    return df_rma


def build_site_month_counts(df_rma_with_month: pd.DataFrame) -> pd.DataFrame:
    counts = (
        df_rma_with_month.groupby(["site_id", "month"])
        .size()
        .reset_index(name="rma_count")
    )
    
    min_month = df_rma_with_month["month"].min()
    max_month = df_rma_with_month["month"].max()
    all_months = pd.period_range(start=min_month, end=max_month, freq="M")
    all_sites = df_rma_with_month["site_id"].unique()

    full_index = pd.MultiIndex.from_product(
        [all_sites, all_months],
        names=["site_id", "month"],
    )

    site_month = (
        counts.set_index(["site_id", "month"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )

    return site_month


def add_baseline_and_zscores(site_month: pd.DataFrame) -> pd.DataFrame:
    stats = (
        site_month.groupby("site_id")["rma_count"]
        .agg(mean_site="mean", std_site="std")
        .reset_index()
    )
    site_month = site_month.merge(stats, on="site_id", how="left")

    std = site_month["std_site"].replace(0, pd.NA)
    site_month["z_score"] = (site_month["rma_count"] - site_month["mean_site"]) / std

    return site_month


def build_fact_shipment(
    purchase_orders: pd.DataFrame,
    shipments: pd.DataFrame,
    transit_events: pd.DataFrame,
    sites: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build fact_shipment at grain: one row per shipment_id.

    Includes:
      - shipment-level info (qty, mode, incoterm, origin, dest site)
      - transit event summary (num events, first/last timestamps, last status)
      - actual delivery date derived from transit_events
      - derived metrics: planned_transit_days, transit_time_days, delay_days, delayed_flag
      - PO context: sku_id, supplier_id
      - destination site attributes (region, country, type, operator)
      - data quality flags: invalid_transit_flag, invalid_planned_transit_flag
    """

    events_agg = (
        transit_events
        .groupby("shipment_id")
        .agg(
            num_transit_events=("event_ts", "size"),
            first_event_ts=("event_ts", "min"),
            last_event_ts=("event_ts", "max"),
        )
        .reset_index()
    )

    last_event = (
        transit_events
        .sort_values("event_ts")
        .groupby("shipment_id")
        .tail(1)[["shipment_id", "event_status", "location_type"]]
        .rename(
            columns={
                "event_status": "last_event_status",
                "location_type": "last_event_location_type",
            }
        )
    )

    delivered_mask = transit_events["event_status"] == "Delivered"
    delivered = (
        transit_events[delivered_mask]
        .groupby("shipment_id")["event_ts"]
        .max()
        .rename("actual_delivery_date")
        .reset_index()
    )

    fact_ship = shipments.copy()

    for col in ["ship_date", "eta_date"]:
        if col in fact_ship.columns and not pd.api.types.is_datetime64_any_dtype(
            fact_ship[col]
        ):
            fact_ship[col] = pd.to_datetime(fact_ship[col], errors="coerce")

    fact_ship = fact_ship.merge(events_agg, on="shipment_id", how="left")
    fact_ship = fact_ship.merge(last_event, on="shipment_id", how="left")
    fact_ship = fact_ship.merge(delivered, on="shipment_id", how="left")

    po_cols = [
        "po_id",
        "sku_id",
        "supplier_id",
        "order_date",
        "region",
        "country",
    ]
    po_cols = [c for c in po_cols if c in purchase_orders.columns]

    fact_ship = fact_ship.merge(
        purchase_orders[po_cols],
        on="po_id",
        how="left",
        suffixes=("", "_po"),
    )

    site_cols = [
        "site_id",
        "region",
        "country",
        "site_type",
        "operator",
    ]
    site_cols = [c for c in site_cols if c in sites.columns]

    sites_renamed = (
        sites[site_cols]
        .rename(
            columns={
                "site_id": "dest_site_id",
                "region": "dest_site_region",
                "country": "dest_site_country",
                "site_type": "dest_site_type",
                "operator": "dest_site_operator",
            }
        )
    )

    fact_ship = fact_ship.merge(
        sites_renamed,
        on="dest_site_id",
        how="left",
    )

    if "ship_date" in fact_ship.columns and "eta_date" in fact_ship.columns:
        fact_ship["planned_transit_days"] = (
            fact_ship["eta_date"] - fact_ship["ship_date"]
        ).dt.days

        # NOTE: flag obviously broken planned transits (ETA before ship date)
        fact_ship["invalid_planned_transit_flag"] = (
            fact_ship["planned_transit_days"] < 0
        )

    if "ship_date" in fact_ship.columns and "actual_delivery_date" in fact_ship.columns:
        fact_ship["transit_time_days"] = (
            fact_ship["actual_delivery_date"] - fact_ship["ship_date"]
        ).dt.days

    # NOTE: negative values here mean early delivery (valid)
    if "eta_date" in fact_ship.columns and "actual_delivery_date" in fact_ship.columns:
        fact_ship["delay_days"] = (
            fact_ship["actual_delivery_date"] - fact_ship["eta_date"]
        ).dt.days

    # NOTE: physically impossible: delivered before ship_date
    if "actual_delivery_date" in fact_ship.columns and "ship_date" in fact_ship.columns:
        invalid_transit_mask = (
            fact_ship["actual_delivery_date"].notna()
            & fact_ship["ship_date"].notna()
            & (fact_ship["actual_delivery_date"] < fact_ship["ship_date"])
        )
    else:
        invalid_transit_mask = pd.Series(False, index=fact_ship.index)

    fact_ship["invalid_transit_flag"] = invalid_transit_mask

    # NOTE: for invalid transits, null-out the derived metrics so they don't pollute models
    for col in ["transit_time_days", "delay_days"]:
        if col in fact_ship.columns:
            fact_ship.loc[invalid_transit_mask, col] = pd.NA

    fact_ship["delayed_flag"] = False
    if "delay_days" in fact_ship.columns:
        fact_ship.loc[
            fact_ship["delay_days"].notna()
            & (fact_ship["delay_days"] > 0)
            & (~fact_ship["invalid_transit_flag"]),
            "delayed_flag",
        ] = True

    if "num_transit_events" in fact_ship.columns:
        fact_ship["num_transit_events"] = fact_ship["num_transit_events"].fillna(0)

    return fact_ship


def build_fact_purchase_order(
    purchase_orders: pd.DataFrame,
    fact_shipment: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build fact_purchase_order at grain: one row per po_id (+ sku_id).

    Uses:
      - purchase_orders: base PO info
      - fact_shipment: shipment aggregates per PO

    Output includes:
      - order_qty, unit_price_usd
      - total_shipped_qty, num_shipments
      - first_receipt_date, last_receipt_date
      - promised_lead_time_days, actual_lead_time_days, lead_time_delta_days
      - po_fully_delivered_flag, po_late_flag
      - plus original PO context (region, country, status, supplier_id, sku_id)
    """

    for col in ["order_date", "promised_date"]:
        if col in purchase_orders.columns and not pd.api.types.is_datetime64_any_dtype(
            purchase_orders[col]
        ):
            purchase_orders[col] = pd.to_datetime(purchase_orders[col], errors="coerce")

    for col in ["actual_delivery_date"]:
        if col in fact_shipment.columns and not pd.api.types.is_datetime64_any_dtype(
            fact_shipment[col]
        ):
            fact_shipment[col] = pd.to_datetime(fact_shipment[col], errors="coerce")

    shipment_agg = (
        fact_shipment
        .groupby("po_id")
        .agg(
            total_shipped_qty=("ship_qty", "sum"),
            num_shipments=("shipment_id", "nunique"),
            first_receipt_date=("actual_delivery_date", "min"),
            last_receipt_date=("actual_delivery_date", "max"),
            avg_delay_days=("delay_days", "mean"),
            delay_rate=("delayed_flag", "mean"),
        )
        .reset_index()
    )

    fact_po = purchase_orders.copy()

    fact_po = fact_po.merge(
        shipment_agg,
        on="po_id",
        how="left",
    )

    if "total_shipped_qty" in fact_po.columns:
        fact_po["total_shipped_qty"] = fact_po["total_shipped_qty"].fillna(0)

    if "num_shipments" in fact_po.columns:
        fact_po["num_shipments"] = fact_po["num_shipments"].fillna(0).astype("int64")

    if "promised_date" in fact_po.columns and "order_date" in fact_po.columns:
        fact_po["promised_lead_time_days"] = (
            fact_po["promised_date"] - fact_po["order_date"]
        ).dt.days

    if "last_receipt_date" in fact_po.columns and "order_date" in fact_po.columns:
        fact_po["actual_lead_time_days"] = (
            fact_po["last_receipt_date"] - fact_po["order_date"]
        ).dt.days

    if "actual_lead_time_days" in fact_po.columns and "promised_lead_time_days" in fact_po.columns:
        fact_po["lead_time_delta_days"] = (
            fact_po["actual_lead_time_days"] - fact_po["promised_lead_time_days"]
        )

    if "order_qty" in fact_po.columns and "total_shipped_qty" in fact_po.columns:
        fact_po["po_fully_delivered_flag"] = (
            fact_po["total_shipped_qty"] >= fact_po["order_qty"]
        )

    fact_po["po_late_flag"] = False
    if (
        "last_receipt_date" in fact_po.columns
        and "promised_date" in fact_po.columns
    ):
        mask_has_receipt = fact_po["last_receipt_date"].notna()
        fact_po.loc[
            mask_has_receipt
            & (fact_po["last_receipt_date"] > fact_po["promised_date"]),
            "po_late_flag",
        ] = True

    return fact_po


def build_core_fact_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function:
      - loads raw tables
      - builds fact_shipment
      - builds fact_purchase_order
    """
    purchase_orders = load_purchase_orders()
    shipments = load_shipments()
    transit_events = load_transit_events()
    sites = load_sites()

    fact_ship = build_fact_shipment(
        purchase_orders=purchase_orders,
        shipments=shipments,
        transit_events=transit_events,
        sites=sites,
    )

    fact_po = build_fact_purchase_order(
        purchase_orders=purchase_orders,
        fact_shipment=fact_ship,
    )

    return fact_po, fact_ship


if __name__ == "__main__":
    fact_po, fact_ship = build_core_fact_tables()
    print("fact_shipment shape:", fact_ship.shape)
    print("fact_purchase_order shape:", fact_po.shape)
    print(fact_ship.head())
    print(fact_po.head())
