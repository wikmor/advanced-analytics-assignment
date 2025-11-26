"""
RMA Spike Detection Dashboard

Multi-page Streamlit application for analyzing RMA spikes with:
- Executive overview with KPIs
- Site-level deep dive analysis
- Regional patterns and comparisons
- Root cause exploration
- Business impact assessment
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="RMA Spike Detection Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .alert-high {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
    }
    .alert-medium {
        background-color: #fff3e0;
        border-left: 5px solid #ff9800;
    }
    .alert-low {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_all_data():
    """Load all spike detection outputs"""
    data = {}

    data['spike_sites'] = pd.read_csv("outputs/spike_sites_with_impact.csv")
    data['spike_months'] = pd.read_csv("outputs/spike_months_detailed.csv")
    data['high_priority'] = pd.read_csv("outputs/high_priority_spike_sites.csv")
    data['regional'] = pd.read_csv("outputs/spike_regional_summary.csv")

    data['spike_months']['month'] = pd.to_datetime(data['spike_months']['month'])

    return data

@st.cache_data
def load_raw_data():
    """Load raw RMA data for detailed analysis"""
    try:
        from src.data_ingestion import load_all
        dfs = load_all()
        return dfs
    except Exception as e:
        st.warning(f"Could not load raw data: {e}")
        return None

data = load_all_data()
raw_data = load_raw_data()

st.sidebar.title("🔍 Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["📈 Executive Overview", "🏢 Site Analysis", "🌍 Regional Patterns", "💰 Business Impact", "🔧 Root Cause Explorer"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Quick Stats")
st.sidebar.metric("Total Sites Analyzed", f"{data['spike_sites']['site_id'].nunique():,}")
st.sidebar.metric("Sites with Spikes", f"{len(data['spike_sites']):,}")
st.sidebar.metric("High Priority Sites", f"{len(data['high_priority']):,}")
st.sidebar.metric("Total Cost Impact", f"${data['spike_sites']['estimated_spike_cost'].sum():,.0f}")

if page == "📈 Executive Overview":
    st.title("📈 RMA Spike Detection - Executive Overview")
    st.markdown("Real-time monitoring of abnormal RMA patterns across the network")

    # Top KPI row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        spike_rate = len(data['spike_sites']) / data['spike_sites']['site_id'].nunique() * 100
        st.metric(
            label="Spike Rate",
            value=f"{spike_rate:.1f}%",
            delta=f"{len(data['spike_sites'])} sites affected"
        )

    with col2:
        total_cost = data['spike_sites']['estimated_spike_cost'].sum()
        st.metric(
            label="Total Financial Impact",
            value=f"${total_cost/1e6:.2f}M",
            delta=f"${total_cost/len(data['spike_sites']):,.0f} avg/site"
        )

    with col3:
        total_customers = data['spike_sites']['affected_customers'].sum()
        st.metric(
            label="Customers Affected",
            value=f"{total_customers:,}",
            delta=f"{len(data['spike_months'])} spike months"
        )

    with col4:
        urgent_sites = len(data['high_priority'])
        st.metric(
            label="Urgent Action Required",
            value=f"{urgent_sites}",
            delta=f"Priority ≥70",
            delta_color="inverse"
        )
    
    st.markdown("---")

    # Main visualizations
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📅 Spike Trends Over Time")
        
        monthly_spikes = data['spike_months'].groupby(
            data['spike_months']['month'].dt.to_period('M')
        ).size().reset_index(name='spike_count')
        monthly_spikes['month'] = monthly_spikes['month'].dt.to_timestamp()
        
        fig = px.line(
            monthly_spikes, 
            x='month', 
            y='spike_count',
            title='Number of Sites with Spikes per Month',
            labels={'spike_count': 'Sites with Spikes', 'month': 'Month'}
        )
        fig.update_traces(mode='lines+markers', line_color='#f44336', line_width=3)
        fig.update_layout(height=400, hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("⚠️ Priority Distribution")

        priority_bins = pd.cut(
            data['spike_sites']['priority_score'],
            bins=[0, 50, 70, 100],
            labels=['Low (0-50)', 'Medium (50-70)', 'High (70-100)']
        )
        priority_counts = priority_bins.value_counts().sort_index()

        fig = go.Figure(data=[go.Pie(
            labels=priority_counts.index,
            values=priority_counts.values,
            hole=0.4,
            marker_colors=['#4caf50', '#ff9800', '#f44336']
        )])
        fig.update_layout(height=400, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("🚨 Top 10 Priority Sites Requiring Immediate Attention")

    top_sites = data['high_priority'].nlargest(10, 'priority_score')[[
        'site_id', 'region', 'spike_months', 'total_spike_rmas', 
        'estimated_spike_cost', 'priority_score'
    ]].copy()

    top_sites['estimated_spike_cost'] = top_sites['estimated_spike_cost'].apply(lambda x: f"${x:,.0f}")
    top_sites['priority_score'] = top_sites['priority_score'].apply(lambda x: f"{x:.1f}")
    
    st.dataframe(
        top_sites,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")
    st.subheader("🌍 Regional Impact Overview")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            data['regional'].sort_values('total_cost', ascending=True),
            y='region',
            x='total_cost',
            orientation='h',
            title='Total Cost by Region',
            labels={'total_cost': 'Total Cost ($)', 'region': 'Region'},
            color='total_cost',
            color_continuous_scale='Reds'
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            data['regional'].sort_values('spike_sites', ascending=True),
            y='region',
            x='spike_sites',
            orientation='h',
            title='Number of Spike Sites by Region',
            labels={'spike_sites': 'Number of Sites', 'region': 'Region'},
            color='spike_sites',
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

elif page == "🏢 Site Analysis":
    st.title("🏢 Site-Level Deep Dive Analysis")

    # Site selector
    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        site_id = st.selectbox(
            "Select Site for Analysis",
            options=sorted(data['spike_sites']['site_id'].tolist()),
            index=0
        )

    site_data = data['spike_sites'][data['spike_sites']['site_id'] == site_id].iloc[0]

    with col2:
        priority_color = (
            "🔴" if site_data['priority_score'] >= 70 
            else "🟡" if site_data['priority_score'] >= 50 
            else "🟢"
        )
        st.metric("Priority Score", f"{priority_color} {site_data['priority_score']:.1f}")

    with col3:
        st.metric("Max Z-Score", f"{site_data['max_z_score']:.2f}")

    # Site metadata
    st.markdown("### 📋 Site Information")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Region", site_data.get('region', 'N/A'))
    with col2:
        st.metric("Country", site_data.get('country', 'N/A'))
    with col3:
        st.metric("Site Type", site_data.get('site_type', 'N/A'))
    with col4:
        st.metric("Operator", site_data.get('operator', 'N/A'))

    st.markdown("---")

    # Spike timeline
    st.markdown("### 📅 Spike Timeline")

    site_spikes = data['spike_months'][data['spike_months']['site_id'] == site_id].copy()
    site_spikes = site_spikes.sort_values('month')

    if len(site_spikes) > 0:
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('RMA Count Over Time', 'Z-Score Severity'),
            vertical_spacing=0.15,
            row_heights=[0.5, 0.5]
        )

        # RMA count with baseline
        fig.add_trace(
            go.Scatter(
                x=site_spikes['month'],
                y=site_spikes['rma_count'],
                mode='lines+markers',
                name='RMA Count',
                line=dict(color='#f44336', width=3),
                marker=dict(size=10)
            ),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(
                x=site_spikes['month'],
                y=site_spikes['mean_site'],
                mode='lines',
                name='Site Baseline (Mean)',
                line=dict(color='#2196f3', width=2, dash='dash')
            ),
            row=1, col=1
        )

        # Z-scores
        fig.add_trace(
            go.Bar(
                x=site_spikes['month'],
                y=site_spikes['z_score'],
                name='Z-Score',
                marker_color='#ff9800'
            ),
            row=2, col=1
        )

        fig.add_hline(y=3, line_dash="dash", line_color="red", row=2, col=1,
                     annotation_text="Threshold (3σ)")

        fig.update_xaxes(title_text="Month", row=2, col=1)
        fig.update_yaxes(title_text="RMA Count", row=1, col=1)
        fig.update_yaxes(title_text="Z-Score", row=2, col=1)
        
        fig.update_layout(height=600, showlegend=True, hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No spike data available for this site")

    # Business impact
    st.markdown("---")
    st.markdown("### 💰 Business Impact")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Spike Months",
            site_data['spike_months'],
            help="Number of months with abnormal RMA spikes"
        )

    with col2:
        st.metric(
            "Total RMAs in Spikes",
            f"{site_data['total_spike_rmas']:,}",
            help="Total RMA count during spike periods"
        )

    with col3:
        st.metric(
            "Estimated Cost",
            f"${site_data['estimated_spike_cost']:,.0f}",
            help="Financial impact of excess returns"
        )

    # Root cause section
    if raw_data is not None:
        st.markdown("---")
        st.markdown("### 🔍 Root Cause Analysis")

        with st.expander("View Detailed Root Cause Breakdown", expanded=False):
            try:
                from src.spike_root_cause import analyze_spike_root_causes

                root_causes = analyze_spike_root_causes(
                    rma_returns=raw_data['rma_returns'],
                    skus=raw_data['skus'],
                    site_id=site_id,
                    spike_months=None
                )
                
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**Top Vendors**")
                    st.dataframe(
                        root_causes['vendor_concentration'].head(5),
                        use_container_width=True,
                        hide_index=True
                    )

                with col2:
                    st.markdown("**Top Failure Reasons**")
                    st.dataframe(
                        root_causes['reason_breakdown'].head(5),
                        use_container_width=True,
                        hide_index=True
                    )

            except Exception as e:
                st.error(f"Could not generate root cause analysis: {e}")

elif page == "🌍 Regional Patterns":
    st.title("🌍 Regional Patterns & Comparisons")

    st.markdown("### 📊 Regional Performance Overview")

    # Regional summary table
    regional_display = data['regional'].copy()
    regional_display['total_cost'] = regional_display['total_cost'].apply(lambda x: f"${x:,.0f}")
    regional_display['avg_priority'] = regional_display['avg_priority'].apply(lambda x: f"{x:.1f}")

    st.dataframe(regional_display, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Regional comparisons
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 💸 Cost Impact by Region")
        fig = px.treemap(
            data['regional'],
            path=['region'],
            values='total_cost',
            color='total_cost',
            color_continuous_scale='Reds',
            title='Cost Impact Distribution'
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### 📍 Site Distribution")
        fig = px.scatter(
            data['regional'],
            x='spike_sites',
            y='total_rmas',
            size='total_cost',
            color='avg_priority',
            hover_data=['region'],
            labels={
                'spike_sites': 'Number of Spike Sites',
                'total_rmas': 'Total RMAs',
                'avg_priority': 'Avg Priority'
            },
            title='Sites vs RMAs (size = cost)',
            color_continuous_scale='Viridis'
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    # Regional deep dive
    st.markdown("---")
    st.markdown("### 🔍 Regional Deep Dive")

    selected_region = st.selectbox(
        "Select Region",
        options=sorted(data['spike_sites']['region'].dropna().unique())
    )

    region_sites = data['spike_sites'][data['spike_sites']['region'] == selected_region]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Sites in Region", len(region_sites))
    with col2:
        st.metric("Total Cost", f"${region_sites['estimated_spike_cost'].sum():,.0f}")
    with col3:
        st.metric("Avg Priority", f"{region_sites['priority_score'].mean():.1f}")

    # Top sites in region
    st.markdown(f"#### Top Sites in {selected_region}")
    top_region_sites = region_sites.nlargest(10, 'priority_score')[[
        'site_id', 'spike_months', 'total_spike_rmas', 'estimated_spike_cost', 'priority_score'
    ]].copy()

    fig = px.bar(
        top_region_sites,
        x='site_id',
        y='priority_score',
        color='estimated_spike_cost',
        title=f'Top 10 Priority Sites in {selected_region}',
        labels={'priority_score': 'Priority Score', 'site_id': 'Site ID'},
        color_continuous_scale='Reds'
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

elif page == "💰 Business Impact":
    st.title("💰 Business Impact Assessment")

    st.markdown("### 📈 Financial Overview")

    col1, col2, col3, col4 = st.columns(4)

    total_cost = data['spike_sites']['estimated_spike_cost'].sum()
    avg_cost = data['spike_sites']['estimated_spike_cost'].mean()
    max_cost = data['spike_sites']['estimated_spike_cost'].max()
    high_cost_sites = (data['spike_sites']['estimated_spike_cost'] >= 50000).sum()

    with col1:
        st.metric("Total Cost Impact", f"${total_cost/1e6:.2f}M")
    with col2:
        st.metric("Average per Site", f"${avg_cost:,.0f}")
    with col3:
        st.metric("Maximum Site Cost", f"${max_cost:,.0f}")
    with col4:
        st.metric("Sites >$50K", high_cost_sites)

    st.markdown("---")

    st.markdown("### 💵 Cost Distribution Analysis")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            data['spike_sites'],
            x='estimated_spike_cost',
            nbins=30,
            title='Distribution of Site Costs',
            labels={'estimated_spike_cost': 'Estimated Cost ($)'},
            color_discrete_sequence=['#2196f3']
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        cost_priority = data['spike_sites'].copy()
        cost_priority['priority_tier'] = pd.cut(
            cost_priority['priority_score'],
            bins=[0, 50, 70, 100],
            labels=['Low', 'Medium', 'High']
        )

        cost_by_priority = cost_priority.groupby('priority_tier')['estimated_spike_cost'].sum().reset_index()

        fig = go.Figure(data=[go.Pie(
            labels=cost_by_priority['priority_tier'],
            values=cost_by_priority['estimated_spike_cost'],
            hole=0.4,
            marker_colors=['#4caf50', '#ff9800', '#f44336']
        )])
        fig.update_layout(title='Cost Distribution by Priority', height=400)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("### 📊 ROI Potential")

    st.info("""
    **Estimated ROI Scenarios:**

    If remediation actions reduce spike frequency by:
    - **25% reduction** → Savings: ${:,.0f}
    - **50% reduction** → Savings: ${:,.0f}
    - **75% reduction** → Savings: ${:,.0f}

    *Assumes remediation cost of $5,000 per site on average*
    """.format(
        total_cost * 0.25 - (len(data['spike_sites']) * 5000),
        total_cost * 0.50 - (len(data['spike_sites']) * 5000),
        total_cost * 0.75 - (len(data['spike_sites']) * 5000)
    ))

    st.markdown("---")
    st.markdown("### 🎯 Top Cost Drivers")

    top_cost_sites = data['spike_sites'].nlargest(15, 'estimated_spike_cost')

    fig = px.bar(
        top_cost_sites,
        y='site_id',
        x='estimated_spike_cost',
        orientation='h',
        title='Top 15 Sites by Financial Impact',
        labels={'estimated_spike_cost': 'Estimated Cost ($)', 'site_id': 'Site ID'},
        color='priority_score',
        color_continuous_scale='Reds'
    )
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

elif page == "🔧 Root Cause Explorer":
    st.title("🔧 Root Cause Explorer")

    if raw_data is None:
        st.error("Raw data not available. Cannot perform root cause analysis.")
    else:
        st.markdown("### 🔍 Analyze Root Causes Across Multiple Sites")

        selected_sites = st.multiselect(
            "Select Sites to Analyze",
            options=sorted(data['high_priority']['site_id'].tolist()),
            default=data['high_priority']['site_id'].tolist()[:5],
            help="Select up to 10 sites for comparative analysis"
        )

        if len(selected_sites) == 0:
            st.warning("Please select at least one site")
        elif len(selected_sites) > 10:
            st.warning("Please select at most 10 sites for performance reasons")
        else:
            try:
                from src.spike_root_cause import analyze_spike_root_causes

                # Aggregate root causes across selected sites
                all_vendors = []
                all_reasons = []

                for site_id in selected_sites:
                    rc = analyze_spike_root_causes(
                        rma_returns=raw_data['rma_returns'],
                        skus=raw_data['skus'],
                        site_id=site_id,
                        spike_months=None
                    )

                    vendor_df = rc['vendor_concentration'].copy()
                    vendor_df['site_id'] = site_id
                    all_vendors.append(vendor_df)

                    reason_df = rc['reason_breakdown'].copy()
                    reason_df['site_id'] = site_id
                    all_reasons.append(reason_df)

                vendors_combined = pd.concat(all_vendors)
                reasons_combined = pd.concat(all_reasons)

                st.markdown("---")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("### 🏭 Vendor Analysis")

                    top_vendors = vendors_combined.groupby('vendor_name')['return_count'].sum().nlargest(10)

                    fig = px.bar(
                        x=top_vendors.values,
                        y=top_vendors.index,
                        orientation='h',
                        title='Top 10 Vendors (Aggregated Returns)',
                        labels={'x': 'Total Returns', 'y': 'Vendor'}
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    st.markdown("### ⚠️ Failure Reason Analysis")

                    top_reasons = reasons_combined.groupby('reason_code')['return_count'].sum().nlargest(10)

                    fig = px.bar(
                        x=top_reasons.values,
                        y=top_reasons.index,
                        orientation='h',
                        title='Top 10 Failure Reasons (Aggregated)',
                        labels={'x': 'Total Returns', 'y': 'Reason Code'},
                        color=top_reasons.values,
                        color_continuous_scale='Reds'
                    )
                    fig.update_layout(height=400, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

                st.markdown("---")
                st.markdown("### 📋 Detailed Site Comparison")

                tab1, tab2 = st.tabs(["Vendor Breakdown", "Failure Reasons"])

                with tab1:
                    vendor_pivot = vendors_combined.pivot_table(
                        index='vendor_name',
                        columns='site_id',
                        values='return_count',
                        fill_value=0
                    )

                    st.dataframe(vendor_pivot, use_container_width=True)

                with tab2:
                    reason_pivot = reasons_combined.pivot_table(
                        index='reason_code',
                        columns='site_id',
                        values='return_count',
                        fill_value=0
                    )

                    st.dataframe(reason_pivot, use_container_width=True)

            except Exception as e:
                st.error(f"Error performing root cause analysis: {e}")
                st.exception(e)

st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666;'>
        <small>RMA Spike Detection Dashboard | Data refreshed from latest pipeline run</small>
    </div>
""", unsafe_allow_html=True)
