# Advanced Analytics Assignment

## Data Model
```mermaid
erDiagram

    PURCHASE_ORDERS {
        string po_id PK
        string supplier_id FK
        string sku_id FK
        date order_date
        date promised_date
    }

    SHIPMENTS {
        string shipment_id PK
        string po_id FK
        string dest_site_id FK
        date ship_date
        date eta_date
    }

    TRANSIT_EVENTS {
        string shipment_id FK
        date event_ts
        string event_status
    }

    SUPPLIERS {
        string supplier_id PK
    }

    SKUS {
        string sku_id PK
    }

    SITES {
        string site_id PK
    }

    INVENTORY_SNAPSHOTS {
        string site_id FK
        string sku_id FK
        date snapshot_date
    }

    DEPLOYMENTS {
        string site_id FK
        string sku_id FK
        date actual_date
    }

    RMA_RETURNS {
        string site_id FK
        string sku_id FK
        date rma_date
    }

    SUPPLIERS ||--o{ PURCHASE_ORDERS : supplies
    SKUS ||--o{ PURCHASE_ORDERS : contains
    PURCHASE_ORDERS ||--o{ SHIPMENTS : fulfills
    SHIPMENTS ||--o{ TRANSIT_EVENTS : tracked_by
    SITES ||--o{ SHIPMENTS : destination
    SITES ||--o{ INVENTORY_SNAPSHOTS : inventory
    SITES ||--o{ DEPLOYMENTS : deployments
    SITES ||--o{ RMA_RETURNS : rma
    SKUS ||--o{ INVENTORY_SNAPSHOTS : inventory
    SKUS ||--o{ DEPLOYMENTS : deployments
    SKUS ||--o{ RMA_RETURNS : rma
```

## Environment Setup

This project requires **Python 3.10.x**  
(tested and developed using **Python 3.10.12**)

Follow the steps below to set up a clean, reproducible environment.

### 1. Create a virtual environment

#### macOS / Linux
```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

#### Windows
```bash
python -m venv .venv
.\.venv\Scripts\activate
```

### 2. Install project dependencies

```bash
pip install -r requirements.txt
```