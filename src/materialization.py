from pathlib import Path
import pandas as pd

from .data_modeling import build_core_fact_tables


SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
DATA_DIR = REPO_ROOT / "data"

FACT_PO_PATH = DATA_DIR / "fact_purchase_order.parquet"
FACT_SHIP_PATH = DATA_DIR / "fact_shipment.parquet"


def build_and_save_fact_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build fact tables from raw data and save them to Parquet.
    """
    fact_po, fact_ship = build_core_fact_tables()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    fact_po.to_parquet(FACT_PO_PATH, index=False)
    fact_ship.to_parquet(FACT_SHIP_PATH, index=False)

    print(f"Saved fact_purchase_order to {FACT_PO_PATH}")
    print(f"Saved fact_shipment to {FACT_SHIP_PATH}")

    return fact_po, fact_ship


def load_fact_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load fact tables from Parquet if they exist.
    If not, build them from raw and save.
    """
    if FACT_PO_PATH.exists() and FACT_SHIP_PATH.exists():
        print("Loading fact tables from Parquet...")
        fact_po = pd.read_parquet(FACT_PO_PATH)
        fact_ship = pd.read_parquet(FACT_SHIP_PATH)
        return fact_po, fact_ship

    print("Parquet fact tables not found. Building from raw...")
    return build_and_save_fact_tables()


if __name__ == "__main__":
    fact_po, fact_ship = load_fact_tables()
    print("fact_purchase_order:", fact_po.shape)
    print("fact_shipment:", fact_ship.shape)
