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

### How These Solutions Complement Each Other

**Different Detection Methods:**
- **Spike Detection** (Unsupervised): Identifies **temporal anomalies** - "Site X has 5x more returns than usual this month"
- **Warranty Prediction** (Supervised ML): Predicts **inherent product risk** - "SKU Y has 85% probability of being returned under warranty"

**Complementary Signals:**
When both methods flag the same site/SKU combination, confidence is highest:

```
Example: Site ST-00717 Investigation
├─ Spike Detection - "50 RMAs this month (5x normal)"
├─ Warranty Model - "Top SKU at site has 85% warranty probability (Huawei 5G RAN)"
└─ Combined Insight - "Spike driven by high-risk equipment we predicted as problematic"
   Action: Halt Huawei deployments, implement enhanced QC
```

**Real-World Scenarios:**
1. **Validation**: Spike detection finds problem - Warranty model confirms high-risk SKUs present
2. **Root Cause**: Spike detection shows WHERE - Warranty model explains WHY (vendor/category patterns)
3. **Prevention**: Warranty model identifies risky SKUs - Spike detection monitors if deployment causes actual spikes
4. **Prioritization**: Spike detection finds 12 sites - Warranty model reveals 8 have high-risk SKUs - Focus there first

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

### Generate Required Outputs for Dashboard

The dashboard requires output files generated by the analysis notebooks. You have two options:

**Option 1: Run the notebooks** (recommended for full analysis)
```bash
# Run these notebooks to generate all required outputs:
jupyter notebook notebooks/rma_spike_detection.ipynb
jupyter notebook notebooks/warranty_return_prediction.ipynb
```

> **Note:** You can also run these notebooks directly in VS Code (with Jupyter extension), PyCharm Professional or any other IDE with notebook support instead of using the command line.

Execute all cells in each notebook. This will generate:
- `outputs/spike_sites_with_impact.csv`
- `outputs/spike_months_detailed.csv`
- `outputs/high_priority_spike_sites.csv`
- `outputs/spike_regional_summary.csv`
- `outputs/warranty_predictions.csv` (and other warranty-related CSVs)

**Option 2: Run the standalone scripts** (simplified pipeline)
```bash
python run_spike_detection.py
python run_warranty_prediction.py
```

> **Note:** The standalone scripts generate a subset of outputs. For the full dashboard experience, use Option 1.

### Launch Dashboard
```bash
streamlit run quality_dashboard.py
```

---

## Data Models

### Source Data Model (OLTP)
This represents the complete structure of the source transactional data model.

<div align="center">

![Operational Data Model](diagrams/oltp.png)

</div>

### Analytic Data Models (OLAP)
This represents the star schema designed for SKU warranty return prediction.

> **Note**:
> `DIM_CALENDAR` is conceptual - I engineer calendar features directly in Python
> (year, month, day of week, weekend flag, etc.) instead of maintaining a physical table.

<div align="center">

![Analytic Data Model](diagrams/olap.png)

</div>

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
