# Advanced Analytics Assignment

## My Approach

When presented with 7 problem statements, I chose to solve **two complementary problems** that would provide maximum business value:

1. **Warranty Return Prediction** (ML/Data Science) - Predict which SKUs are at risk
2. **RMA Spike Detection** (Statistics/Analytics) - Detect when sites experience abnormal failure rates

**Why these two?**
- They attack the same business problem (RMA quality) from different angles
- One is **proactive** (predict risk before it happens), one is **reactive** (detect when it's happening)
- Combining them provides confidence - if both methods flag the same site/SKU, it's a high-priority action
- I could deliver a **unified dashboard** integrating both solutions

I also investigated **Shipment Delay Prediction** but discovered critical data quality issues (shipment ID reuse, distribution shift). Rather than force a solution with unreliable data, I documented my investigation and focused on problems where the data was more reliable.

---

## How I Built This

### Step 1: Data Exploration
Started with exploratory data analysis to understand the 9 CSV tables and their relationships. Identified:
- RMA returns table as the target for both problems
- Need for dimensional enrichment (SKU attributes, site metadata)

### Step 2: Data Modeling
**Decision**: Build analytical fact tables instead of working with raw CSVs

**Why?**
- Separate concerns: data engineering from analytics
- Reusable: both problems could use the same dimensional tables
- Performant: pre-aggregated features avoid repeated joins
- Professional: mimics real-world data warehouse architecture

**What I built**:
- `fact_warranty_return` - RMA-level grain with 43 engineered features
- `fact_rma_spike_detection` - Site-month grain with baseline statistics
- Dimensional tables: `dim_sku`, `dim_site`, `dim_vendor`

### Step 3: Warranty Prediction (ML Solution)
**Approach**: Random Forest classifier

**Feature engineering**:
1. **Historical features** - Most important! SKU's past warranty rate, RMA frequency
2. **Product attributes** - Vendor, category, technology, costs, physical properties
3. **Site patterns** - Geographic and site-type risk factors
4. **Aggregated statistics** - Vendor/category-level risk scores
5. **Temporal features** - Year, month, quarter patterns

**Key decision**: **Temporal validation**
- Train on past data (pre-2025-04), test on future data (2025-04+)
- Prevents data leakage from historical features
- More realistic production performance (0.72 ROC-AUC)

**Output**: Trained model + SKU risk calculator + vendor rankings

### Step 4: Spike Detection (Statistical Solution)
**Approach**: Z-score anomaly detection

**Why Z-scores?**
- Simple and explainable to business users
- No training data required
- Adapts to each site's baseline
- 3.0 threshold = 99.7% confidence

**Methodology**:
1. Aggregate RMAs by site-month
2. Calculate baseline (mean, std) per site
3. Flag spikes: Z >= 3.0 and count >= 3
4. Root cause analysis: vendor concentration, failure patterns

**Output**: Spike timeline + priority sites + business impact ($$$)

### Step 5: Unified Dashboard
**Decision**: Build one integrated Streamlit app

**Why?**
- Better user experience
- Shows both perspectives on same data
- Demonstrates full-stack capability

**Architecture**:
- Home page: Executive summary showing both solutions
- 5 pages: Spike Detection module
- 5 pages: Warranty Risk Intelligence module

**Design choices**:
- Plotly for interactive visualizations
- Cached data loading
- Business-focused language
- Downloadable reports

---

## How to Run

### Setup
```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Execute Pipelines and Dashboard
```bash
python run_spike_detection.py
python run_warranty_prediction.py
streamlit run quality_dashboard.py
```

---

## Data Models

### Source Data Model (OLTP)
This represents the complete structure of the source transactional data model.

```mermaid
erDiagram

    PURCHASE_ORDERS {
        string po_id PK
        string supplier_id FK
        string sku_id FK
        int order_qty
        float unit_price_usd
        date order_date
        date promised_date
        string region
        string country
        string status
    }

    SHIPMENTS {
        string shipment_id PK
        string po_id FK
        int ship_qty
        string mode
        string incoterm
        string origin_country
        string dest_site_id FK
        date ship_date
        date eta_date
        string status
    }

    TRANSIT_EVENTS {
        string shipment_id FK
        datetime event_ts
        string location_type
        string event_status
    }

    SUPPLIERS {
        string supplier_id PK
        string region
        string country
        string primary_vendor
        float on_time_performance
        bool iso_certified
    }

    SKUS {
        string sku_id PK
        string vendor
        string category
        string technology
        float unit_weight_kg
        float unit_volume_m3
        float std_cost_usd
        int supplier_nominal_lead_time_days
    }

    SITES {
        string site_id PK
        string region
        string country
        string site_type
        string operator
        float latitude
        float longitude
    }

    INVENTORY_SNAPSHOTS {
        string site_id FK
        string sku_id FK
        date snapshot_date
        int on_hand_qty
        int allocated_qty
        int in_transit_qty
    }

    DEPLOYMENTS {
        string project_id PK
        string site_id FK
        string operator
        string sku_id FK
        string phase
        date planned_date
        date actual_date
    }

    RMA_RETURNS {
        string rma_id PK
        string sku_id FK
        string site_id FK
        string reason_code
        date rma_date
        bool under_warranty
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

### Analytic Data Models (OLAP)
This represents the star schema designed for SKU warranty return prediction.

> **Note**:
> `DIM_CALENDAR` is conceptual - I engineer calendar features directly in Python
> (year, month, day of week, weekend flag, etc.) instead of maintaining a physical table.

```mermaid
erDiagram
    FACT_WARRANTY_RETURN ||--o{ DIM_SKU : "sku_id"
    FACT_WARRANTY_RETURN ||--o{ DIM_SITE : "site_id"
    FACT_WARRANTY_RETURN ||--o{ DIM_VENDOR : "vendor"
    FACT_WARRANTY_RETURN }o--|| DIM_CALENDAR : "rma_date"
    
    FACT_WARRANTY_RETURN {
        string rma_id PK
        string sku_id FK
        string site_id FK
        string vendor FK
        date rma_date FK
        boolean under_warranty "Target Variable"
        string reason_code "DOA, Defective, Firmware"
        float vendor_category_risk
        float vendor_technology_risk
        float sku_site_risk
    }
    
    DIM_SKU {
        string sku_id PK
        string vendor
        string category "RAN, Core, Fiber, Packet Core"
        string technology "2G, 3G, 4G, 5G"
        float unit_weight_kg
        float unit_volume_m3
        float std_cost_usd
        int supplier_nominal_lead_time_days
        boolean is_5g
        boolean is_ran
        boolean is_core
        float cost_weight_ratio
        float cost_volume_ratio
        float weight_volume_density
        float sku_warranty_rate "Historical"
        int sku_total_rmas "Historical"
        float sku_rma_frequency "Historical"
        float sku_rma_velocity "Historical"
    }
    
    DIM_SITE {
        string site_id PK
        string region "EMEA, APAC, Americas"
        string country
        string site_type "Cell Site, Data Center"
        boolean is_urban
        boolean is_remote
        float site_warranty_rate "Historical"
        int site_total_rmas "Historical"
        string site_risk_level "Low, Medium, High"
    }
    
    DIM_VENDOR {
        string vendor PK
        int total_skus
        float avg_cost
        float min_cost
        float max_cost
        string vendor_tier "Small, Medium, Large"
        float vendor_warranty_rate "Aggregated"
        int vendor_rma_count "Aggregated"
    }
    
    DIM_CALENDAR {
        date date PK
        int year
        int month
        int quarter
        int day_of_week "0-6, Monday=0"
        int day_of_year "1-365"
        int week_of_year "1-52"
        boolean is_weekend
        string month_name "January-December"
        string quarter_name "Q1-Q4"
    }
```

---

## Business Impact

### What This Solves

**For Procurement**:
- Which vendors have highest warranty risk?
- Should we buy this new SKU? (use risk calculator)
- Which suppliers need quality audits?

**For Operations**:
- Which sites need immediate investigation?
- What's causing the spike? (vendor? failure type?)
- Where should we send field teams?

**For Finance**:
- How much are spikes costing us?
- What should our warranty reserves be?
- Which SKUs drive highest costs?

### Key Insights Discovered
- **High-risk vendors**: Huawei (72.2%), Cisco (71.0%), ZTE (70.8%)
- **High-risk categories**: Fiber, Optical Transport (71.5%)
- **47 sites** with detected spikes
- Historical patterns show clear vendor and category risks

---

## What I Learned / Key Decisions

### Data Quality Matters
The shipment delay investigation taught me that **walking away is valid** when data isn't reliable. Rather than force unreliable predictions, I documented the investigation and moved on

### Fact Tables Scale
Building `fact_warranty_return` took time upfront, but it made modeling fast and repeatable. In production, this star schema would integrate with existing data warehouse.

### Domain Knowledge is Key
Understanding telecom procurement and operations helped me engineer relevant features and interpret results meaningfully.

---

## If I Had More Time

### Short-term Enhancements
- Deploy model retraining pipeline with drift detection
- Build alerting system (Slack notifications for new spikes)
- Add forecasting (predict next month's warranty returns)
- Unit tests for data pipeline

### Production Deployment
- **Data Engineering**: Migrate to Parquet/Delta Lake, orchestrate with Airflow
- **MLOps**: MLflow for experiment tracking, model versioning, A/B testing
- **BI Integration**: Tableau/Power BI dashboards for executives
- **API**: FastAPI for real-time SKU risk scoring
- **Monitoring**: Data quality checks, model drift detection, alerting
- **Containerization**: Dockerize app for cloud deployment
- **CI/CD**: Automate code quality checks, tests and pipelines

---
