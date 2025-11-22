# Advanced Analytics Assignment

## Data Models

### Source Data Model (OLTP)
This is a simplified representation of the source transactional data model.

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

### Analytic Data Model (OLAP)
This is a simplified star schema representation of the analytic data model.

> **Note:**
> `DIM_CALENDAR` below is **conceptual**, it illustrates how dates from fact tables
> map to a standard dimensional-modeling structure.
> In the actual implementation we engineer calendar features directly in Python
> (year, month, day of week, weekend flag, etc.) instead of maintaining a physical calendar table.

```mermaid
erDiagram

    FACT_SHIPMENT {
        string shipment_id PK
        string po_id
        string sku_id
        string supplier_id
        string dest_site_id
        int ship_qty
        date ship_date
        date eta_date
        date actual_delivery_date
        int planned_transit_days
        int transit_time_days
        int delay_days
        bool delayed_flag
        bool invalid_transit_flag
        bool invalid_planned_transit_flag
    }

    FACT_PURCHASE_ORDER {
        string po_id PK
        string supplier_id
        string sku_id
        date order_date
        date promised_date
        int order_qty
        int total_shipped_qty
        int promised_lead_time_days
        int actual_lead_time_days
        int lead_time_delta_days
        bool po_fully_delivered_flag
        bool po_late_flag
    }

    DIM_SUPPLIER {
        string supplier_id PK
        string region
        string country
        float on_time_performance
        bool iso_certified
    }

    DIM_SKU {
        string sku_id PK
        string vendor
        string category
        string technology
        float unit_weight_kg
        float unit_volume_m3
        float std_cost_usd
        int supplier_nominal_lead_time_days
    }

    DIM_SITE {
        string site_id PK
        string region
        string country
        string site_type
        string operator
        float latitude
        float longitude
    }

    DIM_CALENDAR {
        date date PK
        int year
        int month
        int day
        int day_of_week
        bool is_weekend
    }

    FACT_SHIPMENT ||--o{ DIM_SUPPLIER : supplier
    FACT_SHIPMENT ||--o{ DIM_SKU : sku
    FACT_SHIPMENT ||--o{ DIM_SITE : destination_site

    FACT_PURCHASE_ORDER ||--o{ DIM_SUPPLIER : supplier
    FACT_PURCHASE_ORDER ||--o{ DIM_SKU : sku

    FACT_SHIPMENT }o--|| DIM_CALENDAR : ship_date_key
    FACT_PURCHASE_ORDER }o--|| DIM_CALENDAR : order_date_key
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