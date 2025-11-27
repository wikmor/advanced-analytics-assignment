import pandas as pd
import numpy as np

from .data_ingestion import load_rma_returns, load_sites, load_skus


# ============================================================================
# WARRANTY RETURN PREDICTION - Star Schema & Feature Engineering
# ============================================================================

def build_dim_sku(skus: pd.DataFrame) -> pd.DataFrame:
    """
    Build SKU dimension with product attributes.

    Args:
        skus: SKUs dataframe

    Returns:
        DataFrame: dim_sku with comprehensive SKU metadata
    """
    skus = skus.copy()

    # Add product categorization flags
    skus['is_5g'] = skus['technology'].str.contains('5G', case=False, na=False)
    skus['is_ran'] = skus['category'] == 'RAN'
    skus['is_core'] = skus['category'] == 'Core'

    # Cost categories
    skus['cost_category'] = pd.cut(
        skus['std_cost_usd'],
        bins=[0, 500, 1000, 2000, np.inf],
        labels=['Low', 'Medium', 'High', 'Premium']
    )

    # Physical product ratios (EDA confirmed no zeros in physical attributes)
    skus['cost_weight_ratio'] = skus['std_cost_usd'] / skus['unit_weight_kg']
    skus['cost_volume_ratio'] = skus['std_cost_usd'] / skus['unit_volume_m3']
    skus['weight_volume_density'] = skus['unit_weight_kg'] / skus['unit_volume_m3']

    return skus


def build_dim_site(sites: pd.DataFrame) -> pd.DataFrame:
    """
    Build site dimension with location attributes.

    Args:
        sites: Sites dataframe

    Returns:
        DataFrame: dim_site with site metadata
    """
    sites = sites.copy()

    # Add site categorization flags
    sites['is_urban'] = sites['site_type'].isin(['Data Center', 'Integration Center'])
    sites['is_remote'] = sites['site_type'] == 'Cell Site'

    return sites


def build_dim_vendor(skus: pd.DataFrame) -> pd.DataFrame:
    """
    Build vendor dimension from SKU vendor information.

    Args:
        skus: SKUs dataframe

    Returns:
        DataFrame: dim_vendor with vendor metadata
    """

    vendor_dim = skus.groupby('vendor').agg({
        'sku_id': 'count',
        'std_cost_usd': ['mean', 'min', 'max']
    }).reset_index()

    vendor_dim.columns = ['vendor', 'total_skus', 'avg_cost', 'min_cost', 'max_cost']
    vendor_dim['vendor_tier'] = pd.cut(
        vendor_dim['total_skus'],
        bins=[0, 10, 50, np.inf],
        labels=['Small', 'Medium', 'Large']
    )

    return vendor_dim


def build_sku_historical_features(rma_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Build SKU-level historical warranty features.

    Args:
        rma_returns: RMA returns dataframe with warranty status

    Returns:
        DataFrame: SKU historical features
    """
    sku_history = rma_returns.groupby('sku_id').agg({
        'under_warranty': ['mean', 'sum', 'count'],
        'rma_date': ['min', 'max']
    }).reset_index()

    sku_history.columns = ['sku_id', 'sku_warranty_rate', 'sku_warranty_count',
                           'sku_total_rmas', 'sku_first_rma', 'sku_last_rma']

    # Calculate RMA span and frequency
    sku_history['sku_rma_span_days'] = (
        sku_history['sku_last_rma'] - sku_history['sku_first_rma']
    ).dt.days

    # Frequency/velocity only meaningful for SKUs with multiple returns (span > 0)
    # Single-return SKUs get NaN (insufficient history for rate calculation)
    sku_history['sku_rma_frequency'] = np.where(
        sku_history['sku_rma_span_days'] > 0,
        sku_history['sku_total_rmas'] / sku_history['sku_rma_span_days'],
        np.nan
    )

    # RMA velocity (returns per month)
    sku_history['sku_rma_velocity'] = np.where(
        sku_history['sku_rma_span_days'] > 0,
        sku_history['sku_total_rmas'] / (sku_history['sku_rma_span_days'] / 30),
        np.nan
    )

    return sku_history.drop(['sku_first_rma', 'sku_last_rma'], axis=1)


def build_site_historical_features(rma_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Build site-level historical warranty features.

    Args:
        rma_returns: RMA returns dataframe

    Returns:
        DataFrame: Site historical features
    """
    site_history = rma_returns.groupby('site_id').agg({
        'under_warranty': ['mean', 'sum', 'count']
    }).reset_index()

    site_history.columns = ['site_id', 'site_warranty_rate',
                            'site_warranty_count', 'site_total_rmas']

    # Site risk categories
    site_history['site_risk_level'] = pd.cut(
        site_history['site_warranty_rate'],
        bins=[0, 0.5, 0.7, 1.0],
        labels=['Low', 'Medium', 'High']
    )

    return site_history


def build_reason_features(rma_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Build failure reason aggregated features.

    Args:
        rma_returns: RMA returns dataframe

    Returns:
        DataFrame: Reason code features
    """
    reason_features = rma_returns.groupby('reason_code').agg({
        'under_warranty': ['mean', 'count']
    }).reset_index()

    reason_features.columns = ['reason_code', 'reason_warranty_rate', 'reason_count']

    # Reason severity
    reason_features['reason_severity'] = pd.cut(
        reason_features['reason_warranty_rate'],
        bins=[0, 0.5, 0.75, 1.0],
        labels=['Minor', 'Moderate', 'Critical']
    )

    return reason_features


def build_vendor_category_features(rma_returns: pd.DataFrame, skus: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build vendor, category, and technology aggregated features.

    Args:
        rma_returns: RMA returns dataframe
        skus: SKUs dataframe

    Returns:
        tuple of (vendor_features, category_features, technology_features)
    """
    # Merge to get vendor/category/technology
    rma_with_sku = rma_returns.merge(
        skus[['sku_id', 'vendor', 'category', 'technology']],
        on='sku_id',
        how='left'
    )

    # Vendor features
    vendor_features = rma_with_sku.groupby('vendor').agg({
        'under_warranty': ['mean', 'count']
    }).reset_index()
    vendor_features.columns = ['vendor', 'vendor_warranty_rate', 'vendor_rma_count']

    # Category features
    category_features = rma_with_sku.groupby('category').agg({
        'under_warranty': ['mean', 'count']
    }).reset_index()
    category_features.columns = ['category', 'category_warranty_rate', 'category_rma_count']

    # Technology features
    technology_features = rma_with_sku.groupby('technology').agg({
        'under_warranty': ['mean', 'count']
    }).reset_index()
    technology_features.columns = ['technology', 'technology_warranty_rate', 'technology_rma_count']

    return vendor_features, category_features, technology_features


def build_fact_warranty_return() -> pd.DataFrame:
    """
    Build fact table for warranty returns with all features.

    This is the star schema fact table connecting all dimensions
    and containing measures for warranty prediction.

    Returns:
        DataFrame: fact_warranty_return with all features for modeling
    """
    rma_returns = load_rma_returns()
    skus = load_skus()
    sites = load_sites()

    dim_sku = build_dim_sku(skus)
    dim_site = build_dim_site(sites)
    dim_vendor = build_dim_vendor(skus)

    sku_history = build_sku_historical_features(rma_returns)
    site_history = build_site_historical_features(rma_returns)
    reason_features = build_reason_features(rma_returns)
    vendor_features, category_features, technology_features = build_vendor_category_features(
        rma_returns, skus
    )

    fact = rma_returns.copy()

    # Join dimensions
    fact = fact.merge(dim_sku, on='sku_id', how='left', suffixes=('', '_sku'))
    fact = fact.merge(dim_site, on='site_id', how='left', suffixes=('', '_site'))
    fact = fact.merge(dim_vendor, on='vendor', how='left', suffixes=('', '_vendor'))

    # Join historical features
    fact = fact.merge(sku_history, on='sku_id', how='left')
    fact = fact.merge(site_history, on='site_id', how='left')
    fact = fact.merge(reason_features, on='reason_code', how='left')
    fact = fact.merge(vendor_features, on='vendor', how='left')
    fact = fact.merge(category_features, on='category', how='left')
    fact = fact.merge(technology_features, on='technology', how='left')

    # Add temporal features (date dimension)
    fact['rma_year'] = fact['rma_date'].dt.year
    fact['rma_month'] = fact['rma_date'].dt.month
    fact['rma_quarter'] = fact['rma_date'].dt.quarter
    fact['rma_day_of_week'] = fact['rma_date'].dt.dayofweek
    fact['rma_day_of_year'] = fact['rma_date'].dt.dayofyear
    fact['rma_week_of_year'] = fact['rma_date'].dt.isocalendar().week

    # Add interaction features
    fact['vendor_category_risk'] = fact['vendor_warranty_rate'] * fact['category_warranty_rate']
    fact['vendor_technology_risk'] = fact['vendor_warranty_rate'] * fact['technology_warranty_rate']
    fact['sku_site_risk'] = fact['sku_warranty_rate'] * fact['site_warranty_rate']

    return fact


def get_modeling_features() -> list:
    """
    Get the list of features to use for warranty prediction modeling.

    Returns:
        list: Feature column names for modeling
    """
    return [
        # SKU characteristics
        'vendor', 'category', 'technology',
        'unit_weight_kg', 'unit_volume_m3', 'std_cost_usd',
        'supplier_nominal_lead_time_days',
        'cost_weight_ratio', 'cost_volume_ratio', 'weight_volume_density',
        'is_5g', 'is_ran', 'is_core',

        # Site characteristics
        'region', 'country', 'site_type',
        'is_urban', 'is_remote',

        # RMA characteristics
        'reason_code',

        # SKU historical features
        'sku_warranty_rate', 'sku_total_rmas', 'sku_rma_span_days',
        'sku_rma_frequency', 'sku_rma_velocity',

        # Site historical features
        'site_warranty_rate', 'site_total_rmas',

        # Aggregated statistics
        'vendor_warranty_rate', 'vendor_rma_count',
        'category_warranty_rate', 'category_rma_count',
        'technology_warranty_rate', 'technology_rma_count',
        'reason_warranty_rate', 'reason_count',

        # Temporal features
        'rma_year', 'rma_month', 'rma_quarter',
        'rma_day_of_week', 'rma_day_of_year', 'rma_week_of_year',

        # Interaction features
        'vendor_category_risk', 'vendor_technology_risk', 'sku_site_risk'
    ]


def prepare_for_modeling(fact_table: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Prepare fact table for modeling by selecting features and handling missing values.

    Args:
        fact_table: Fact table from build_fact_warranty_return()

    Returns:
        tuple of (prepared_dataframe, target_column_name)
    """
    feature_cols = get_modeling_features()
    target_col = 'under_warranty'

    df_model = fact_table[feature_cols + [target_col]].copy()

    fill_values = {
        'unit_weight_kg': df_model['unit_weight_kg'].median(),
        'unit_volume_m3': df_model['unit_volume_m3'].median(),
        'std_cost_usd': df_model['std_cost_usd'].median(),
        'supplier_nominal_lead_time_days': df_model['supplier_nominal_lead_time_days'].median(),
        'cost_weight_ratio': df_model['cost_weight_ratio'].median(),
        'cost_volume_ratio': df_model['cost_volume_ratio'].median(),
        'weight_volume_density': df_model['weight_volume_density'].median(),
        'site_type': 'Unknown',
        'sku_warranty_rate': 0.5,  # neutral prior
        'sku_total_rmas': 1,
        'sku_rma_span_days': 0,
        'sku_rma_frequency': 0,
        'sku_rma_velocity': 0,
        'site_warranty_rate': df_model['site_warranty_rate'].mean(),
        'site_total_rmas': df_model['site_total_rmas'].median(),
        'vendor_category_risk': df_model['vendor_category_risk'].median(),
        'vendor_technology_risk': df_model['vendor_technology_risk'].median(),
        'sku_site_risk': df_model['sku_site_risk'].median(),
        'is_5g': False,
        'is_ran': False,
        'is_core': False,
        'is_urban': False,
        'is_remote': False
    }

    df_model = df_model.fillna(fill_values)

    return df_model, target_col


# ============================================================================
# RMA SPIKE DETECTION - Site-Month Aggregated Fact Table
# ============================================================================

def build_fact_rma_spike_detection(
    include_site_metadata: bool = True,
    include_product_metadata: bool = False
) -> pd.DataFrame:
    """
    Build fact table optimized for RMA spike detection at site-month grain.

    This is a separate fact table from fact_warranty_return because:
    - Different granularity: aggregated (site-month) vs. row-level (individual returns)
    - Different purpose: anomaly detection vs. supervised ML prediction
    - Different consumers: spike detection algorithm vs. warranty prediction model

    Parameters
    ----------
    include_site_metadata : bool
        Whether to enrich with site dimension (region, type, etc.)
    include_product_metadata : bool
        Whether to include product-level aggregations (vendor mix, categories)

    Returns
    -------
    pd.DataFrame
        Fact table with columns:
        - site_id, month: Grain identifiers
        - rma_count: Measure (number of returns)
        - mean_site, std_site: Site baseline statistics
        - z_score: Anomaly detection metric
        - [Optional] site metadata: region, country, site_type, operator
        - [Optional] product metadata: top_vendor, top_category, vendor_count
    """
    rma_returns = load_rma_returns()

    rma_returns['month'] = rma_returns['rma_date'].dt.to_period('M')

    site_month_counts = (
        rma_returns.groupby(['site_id', 'month'])
        .size()
        .reset_index(name='rma_count')
    )

    # Create complete site-month combinations (including zeros)
    min_month = rma_returns['month'].min()
    max_month = rma_returns['month'].max()
    all_months = pd.period_range(start=min_month, end=max_month, freq='M')
    all_sites = rma_returns['site_id'].unique()

    full_index = pd.MultiIndex.from_product(
        [all_sites, all_months],
        names=['site_id', 'month']
    )

    fact_spike = (
        site_month_counts
        .set_index(['site_id', 'month'])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )

    # Calculate baseline statistics per site (for z-score calculation)
    site_baseline = (
        fact_spike.groupby('site_id')['rma_count']
        .agg(mean_site='mean', std_site='std')
        .reset_index()
    )

    fact_spike = fact_spike.merge(site_baseline, on='site_id', how='left')

    # Calculate z-scores (handling zero standard deviation)
    std_safe = fact_spike['std_site'].replace(0, np.nan)
    fact_spike['z_score'] = (
        (fact_spike['rma_count'] - fact_spike['mean_site']) / std_safe
    )

    # Enrich with site dimension
    if include_site_metadata:
        sites = load_sites()[['site_id', 'region', 'country', 'site_type', 'operator']]
        fact_spike = fact_spike.merge(sites, on='site_id', how='left')

    # Add product-level aggregations for root cause analysis
    if include_product_metadata:
        skus = load_skus()
        rma_with_product = rma_returns.merge(
            skus[['sku_id', 'vendor', 'category']],
            on='sku_id',
            how='left'
        )

        # Aggregate vendor/category info per site-month
        product_agg = rma_with_product.groupby(['site_id', 'month']).agg(
            top_vendor=('vendor', lambda x: x.mode()[0] if len(x.mode()) > 0 else None),
            top_category=('category', lambda x: x.mode()[0] if len(x.mode()) > 0 else None),
            vendor_count=('vendor', 'nunique'),
            category_count=('category', 'nunique')
        ).reset_index()

        fact_spike = fact_spike.merge(
            product_agg,
            on=['site_id', 'month'],
            how='left'
        )

    return fact_spike


if __name__ == "__main__":
    # Test warranty prediction fact table
    print("=" * 60)
    print("Building fact_warranty_return (row-level, for ML)...")
    print("=" * 60)
    fact_warranty = build_fact_warranty_return()
    print(f"Shape: {fact_warranty.shape}")
    print(f"Grain: One row per RMA return")
    print(f"Purpose: Supervised ML warranty prediction")
    print("\nSample:")
    print(fact_warranty[['site_id', 'sku_id', 'rma_date', 'under_warranty']].head(3))

    # Test spike detection fact table
    print("\n" + "=" * 60)
    print("Building fact_rma_spike_detection (aggregated, for anomaly detection)...")
    print("=" * 60)
    fact_spike = build_fact_rma_spike_detection(
        include_site_metadata=True,
        include_product_metadata=True
    )
    print(f"Shape: {fact_spike.shape}")
    print(f"Grain: One row per site-month combination")
    print(f"Purpose: Statistical anomaly detection")
    print("\nSample:")
    print(fact_spike[['site_id', 'month', 'rma_count', 'z_score', 'region']].head(3))
