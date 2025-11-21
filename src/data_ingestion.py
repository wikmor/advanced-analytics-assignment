from pathlib import Path
from typing import Optional

import pandas as pd


SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
DATA_DIR = REPO_ROOT / "data"


def _read_csv(filename: str, data_dir: Path = DATA_DIR, parse_dates: Optional[list] = None) -> pd.DataFrame:
    path = data_dir / filename
    kwargs = {}
    if parse_dates:
        kwargs["parse_dates"] = parse_dates
    df = pd.read_csv(path, **kwargs)
    return df


def load_deployments(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = _read_csv("deployments.csv", data_dir, parse_dates=["planned_date", "actual_date"])
    return df


def load_inventory_snapshots(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = _read_csv("inventory_snapshots.csv", data_dir, parse_dates=["snapshot_date"])
    df["on_hand_qty"] = pd.to_numeric(df["on_hand_qty"], errors="coerce")
    df["allocated_qty"] = pd.to_numeric(df["allocated_qty"], errors="coerce")
    df["in_transit_qty"] = pd.to_numeric(df["in_transit_qty"], errors="coerce")
    return df


def load_purchase_orders(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = _read_csv("purchase_orders.csv", data_dir, parse_dates=["order_date", "promised_date"])
    df["order_qty"] = pd.to_numeric(df["order_qty"], errors="coerce")
    df["unit_price_usd"] = pd.to_numeric(df["unit_price_usd"], errors="coerce")
    return df


def load_rma_returns(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = _read_csv("rma_returns.csv", data_dir, parse_dates=["rma_date"])
    return df


def load_shipments(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = _read_csv("shipments.csv", data_dir, parse_dates=["ship_date", "eta_date"])
    df["ship_qty"] = pd.to_numeric(df["ship_qty"], errors="coerce")
    return df


def load_sites(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = _read_csv("sites.csv", data_dir)
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    return df


def load_skus(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = _read_csv("skus.csv", data_dir)
    df["unit_weight_kg"] = pd.to_numeric(df["unit_weight_kg"], errors="coerce")
    df["unit_volume_m3"] = pd.to_numeric(df["unit_volume_m3"], errors="coerce")
    df["std_cost_usd"] = pd.to_numeric(df["std_cost_usd"], errors="coerce")
    df["supplier_nominal_lead_time_days"] = pd.to_numeric(df["supplier_nominal_lead_time_days"], errors="coerce")
    return df


def load_suppliers(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = _read_csv("suppliers.csv", data_dir)
    return df


def load_transit_events(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = _read_csv("transit_events.csv", data_dir, parse_dates=["event_ts"])
    return df


def load_all(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    return {
        "deployments": load_deployments(data_dir),
        "inventory_snapshots": load_inventory_snapshots(data_dir),
        "purchase_orders": load_purchase_orders(data_dir),
        "rma_returns": load_rma_returns(data_dir),
        "shipments": load_shipments(data_dir),
        "sites": load_sites(data_dir),
        "skus": load_skus(data_dir),
        "suppliers": load_suppliers(data_dir),
        "transit_events": load_transit_events(data_dir),
    }


if __name__ == "__main__":
    dfs = load_all()
    for name, df in dfs.items():
        print(f"{name}: {df.shape}")
