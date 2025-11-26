"""
Root Cause Analysis Module for RMA Spike Detection

This module provides functions to analyze the underlying causes of RMA spikes
at specific sites and calculate business impact metrics.
"""

import pandas as pd
import numpy as np
from typing import Optional


def analyze_spike_root_causes(
    rma_returns: pd.DataFrame,
    skus: pd.DataFrame,
    site_id: str,
    spike_months: Optional[list] = None
) -> dict[str, pd.DataFrame]:
    """
    Analyze root causes for RMA spikes at a specific site.

    Parameters
    ----------
    rma_returns : pd.DataFrame
        Full RMA returns dataset with all returns
    skus : pd.DataFrame
        SKU master data with vendor and category information
    site_id : str
        Site identifier to analyze
    spike_months : list, optional
        List of specific spike months to focus on. If None, analyzes all spikes.

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary containing multiple analysis dataframes:
        - 'vendor_concentration': Vendor distribution during spikes
        - 'reason_breakdown': Failure reason distribution
        - 'warranty_analysis': Warranty vs non-warranty split
        - 'sku_details': Top SKUs involved in spikes
    """

    site_rma = rma_returns[rma_returns['site_id'] == site_id].copy()

    if 'year_month' not in site_rma.columns:
        site_rma['year_month'] = site_rma['rma_date'].dt.to_period('M')

    if spike_months:
        spike_rma = site_rma[site_rma['year_month'].isin(spike_months)]
    else:
        spike_rma = site_rma
    
    spike_rma_enriched = spike_rma.merge(skus, on='sku_id', how='left')

    vendor_concentration = spike_rma_enriched.groupby('vendor').agg(
        return_count=('rma_id', 'count'),
        warranty_rate=('under_warranty', 'mean'),
        unique_skus=('sku_id', 'nunique')
    ).reset_index()
    vendor_concentration.rename(columns={'vendor': 'vendor_name'}, inplace=True)
    vendor_concentration['percentage'] = (
        vendor_concentration['return_count'] / len(spike_rma) * 100
    )
    vendor_concentration = vendor_concentration.sort_values('return_count', ascending=False)

    reason_breakdown = spike_rma.groupby('reason_code').agg(
        return_count=('rma_id', 'count'),
        warranty_rate=('under_warranty', 'mean')
    ).reset_index()
    reason_breakdown['percentage'] = (
        reason_breakdown['return_count'] / len(spike_rma) * 100
    )
    reason_breakdown = reason_breakdown.sort_values('return_count', ascending=False)

    warranty_analysis = pd.DataFrame({
        'category': ['Under Warranty', 'Out of Warranty'],
        'count': [
            spike_rma['under_warranty'].sum(),
            (~spike_rma['under_warranty']).sum()
        ]
    })
    warranty_analysis['percentage'] = (
        warranty_analysis['count'] / len(spike_rma) * 100
    )

    sku_details = spike_rma_enriched.groupby(['sku_id', 'vendor', 'category']).agg(
        return_count=('rma_id', 'count'),
        warranty_rate=('under_warranty', 'mean')
    ).reset_index()
    sku_details.rename(columns={'vendor': 'vendor_name', 'category': 'product_category'}, inplace=True)
    sku_details['percentage'] = (
        sku_details['return_count'] / len(spike_rma) * 100
    )
    sku_details = sku_details.sort_values('return_count', ascending=False)

    return {
        'vendor_concentration': vendor_concentration,
        'reason_breakdown': reason_breakdown,
        'warranty_analysis': warranty_analysis,
        'sku_details': sku_details
    }


def calculate_business_impact(
    spike_sites: pd.DataFrame,
    sites: pd.DataFrame,
    avg_rma_cost: float = 500.0
) -> pd.DataFrame:
    """
    Calculate business impact metrics for sites with RMA spikes.

    Parameters
    ----------
    spike_sites : pd.DataFrame
        DataFrame with spike site identifiers and metrics
    sites : pd.DataFrame
        Site master data with location and importance information
    avg_rma_cost : float
        Average cost per RMA return during spike (default: $500)

    Returns
    -------
    pd.DataFrame
        Enhanced spike_sites dataframe with business impact columns:
        - estimated_spike_cost: Financial cost of excess returns
        - affected_customers: Estimated number of affected customers
        - site_importance: Strategic importance score
        - priority_score: Combined priority ranking
    """

    impact_df = spike_sites.merge(sites, on='site_id', how='left')

    # Assumption: spike months have excess cost compared to baseline
    impact_df['estimated_spike_cost'] = (
        impact_df['total_spike_rmas'] * avg_rma_cost
    )

    # Estimate affected customers (assuming some returns are from same customer)
    # Use a conservative multiplier: 1 customer = 1.5 returns on average
    impact_df['affected_customers'] = (
        impact_df['total_spike_rmas'] / 1.5
    ).astype(int)

    # Calculate site importance score (0-100)
    # Based on: region tier, site type, and historical volume
    site_importance_map = {
        'data_center': 10,
        'office': 5,
        'warehouse': 3,
        'retail': 2
    }

    if 'site_type' in impact_df.columns:
        impact_df['site_importance'] = impact_df['site_type'].map(
            site_importance_map
        ).fillna(5)
    else:
        impact_df['site_importance'] = 5

    # Normalize by site population if available
    if 'site_population' in impact_df.columns:
        impact_df['site_importance'] *= (1 + np.log1p(impact_df['site_population']) / 10)

    # Calculate priority score (weighted combination)
    # Weights: 40% max z-score, 30% financial impact, 30% site importance
    max_z = impact_df['max_z_score'].max()
    max_cost = impact_df['estimated_spike_cost'].max()
    max_importance = impact_df['site_importance'].max()

    impact_df['priority_score'] = (
        0.4 * (impact_df['max_z_score'] / max_z) +
        0.3 * (impact_df['estimated_spike_cost'] / max_cost) +
        0.3 * (impact_df['site_importance'] / max_importance)
    ) * 100

    impact_df['estimated_spike_cost'] = impact_df['estimated_spike_cost'].round(0)
    impact_df['priority_score'] = impact_df['priority_score'].round(1)

    return impact_df.sort_values('priority_score', ascending=False)


def generate_actionable_recommendations(
    root_causes: dict[str, pd.DataFrame],
    business_impact: pd.DataFrame,
    site_id: str
) -> dict[str, list]:
    """
    Generate actionable recommendations based on root cause analysis.

    Parameters
    ----------
    root_causes : dict[str, pd.DataFrame]
        Output from analyze_spike_root_causes function
    business_impact : pd.DataFrame
        Output from calculate_business_impact function
    site_id : str
        Site identifier being analyzed

    Returns
    -------
    dict[str, list]
        Categorized recommendations:
        - 'immediate_actions': Urgent steps to take
        - 'vendor_engagement': Vendor-specific actions
        - 'process_improvements': Long-term process changes
        - 'investigation_areas': Areas needing deeper analysis
    """
    recommendations = {
        'immediate_actions': [],
        'vendor_engagement': [],
        'process_improvements': [],
        'investigation_areas': []
    }

    site_impact = business_impact[business_impact['site_id'] == site_id].iloc[0]

    if site_impact['priority_score'] >= 70:
        recommendations['immediate_actions'].append(
            f"URGENT: Site {site_id} has priority score of {site_impact['priority_score']:.1f}/100. "
            "Initiate emergency response protocol."
        )

    if site_impact['estimated_spike_cost'] >= 50000:
        recommendations['immediate_actions'].append(
            f"Financial impact estimated at ${site_impact['estimated_spike_cost']:,.0f}. "
            "Escalate to senior management."
        )

    vendor_conc = root_causes['vendor_concentration']
    top_vendor = vendor_conc.iloc[0]
    if top_vendor['percentage'] >= 40:
        recommendations['vendor_engagement'].append(
            f"Vendor '{top_vendor['vendor_name']}' accounts for {top_vendor['percentage']:.1f}% "
            f"of spike returns. Schedule urgent quality review meeting."
        )
    elif top_vendor['percentage'] >= 15:
        recommendations['vendor_engagement'].append(
            f"Top vendor '{top_vendor['vendor_name']}' accounts for {top_vendor['percentage']:.1f}% "
            f"of spike returns. Engage in quality discussion to review recent batches."
        )

    if len(vendor_conc[vendor_conc['percentage'] >= 10]) >= 3:
        recommendations['process_improvements'].append(
            "Multiple vendors affected - suggests site-level handling or environmental issues."
            "Review site operating procedures and environmental conditions."
        )
    elif len(vendor_conc) >= 5:
        recommendations['investigation_areas'].append(
            f"Returns distributed across {len(vendor_conc)} vendors."
            "Investigate whether this indicates site-specific handling issues or broader supply chain concerns."
        )

    reason_breakdown = root_causes['reason_breakdown']
    top_reason = reason_breakdown.iloc[0]
    if top_reason['percentage'] >= 50:
        recommendations['investigation_areas'].append(
            f"Primary failure mode: {top_reason['reason_code']} ({top_reason['percentage']:.1f}%). "
            "Conduct detailed failure analysis for this specific issue."
        )
    elif top_reason['percentage'] >= 20:
        recommendations['investigation_areas'].append(
            f"Most common failure mode: {top_reason['reason_code']} ({top_reason['percentage']:.1f}%). "
            "Consider targeted diagnostics and root cause investigation for this failure type."
        )
    
    if len(reason_breakdown[reason_breakdown['percentage'] >= 10]) >= 3:
        recommendations['process_improvements'].append(
            "Multiple failure modes detected. Consider comprehensive site audit"
            "covering installation quality, environmental factors and handling procedures."
        )

    warranty = root_causes['warranty_analysis']
    warranty_pct = warranty[warranty['category'] == 'Under Warranty']['percentage'].values[0]
    if warranty_pct >= 70:
        recommendations['immediate_actions'].append(
            f"{warranty_pct:.1f}% of returns are under warranty."
            "High likelihood of manufacturing defects - engage supplier quality teams."
        )
    elif warranty_pct <= 30:
        recommendations['process_improvements'].append(
            f"Only {warranty_pct:.1f}% under warranty."
            "Consider site training on proper handling and maintenance procedures."
        )

    sku_details = root_causes['sku_details']
    top_sku = sku_details.iloc[0]
    if top_sku['percentage'] >= 30:
        recommendations['investigation_areas'].append(
            f"SKU '{top_sku['sku_id']}' ({top_sku['vendor_name']}) represents {top_sku['percentage']:.1f}% of returns."
            "Investigate batch quality issues or deployment problems for this specific product."
        )
    elif top_sku['percentage'] >= 10:
        recommendations['vendor_engagement'].append(
            f"SKU '{top_sku['sku_id']}' from {top_sku['vendor_name']} shows elevated return rate ({top_sku['percentage']:.1f}%)."
            "Discuss with vendor to identify potential batch or configuration issues."
        )
    else:
        high_variety_skus = len(sku_details[sku_details['percentage'] >= 3])
        if high_variety_skus >= 5:
            recommendations['investigation_areas'].append(
                f"Returns span {high_variety_skus}+ different SKUs with no single dominant product."
                "This pattern suggests site-level factors (environmental, operational or training) rather than product defects."
            )

    return recommendations
