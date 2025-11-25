"""
Warranty Return Prediction Dashboard
Interactive Streamlit application for predicting SKU warranty return probability
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.warranty_prediction import WarrantyPredictor

st.set_page_config(
    page_title="Warranty Return Prediction",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 5px;
    }
    h1 {
        color: #1f77b4;
    }
    h2 {
        color: #2c3e50;
        margin-top: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load all necessary datasets"""
    try:
        rma_returns = pd.read_csv('data/rma_returns.csv')
        skus = pd.read_csv('data/skus.csv')
        sites = pd.read_csv('data/sites.csv')
        
        try:
            predictions = pd.read_csv('outputs/warranty_predictions.csv')
        except:
            predictions = None
            
        try:
            vendor_risk = pd.read_csv('outputs/vendor_warranty_risk.csv')
        except:
            vendor_risk = None
            
        try:
            category_risk = pd.read_csv('outputs/category_warranty_risk.csv')
        except:
            category_risk = None
            
        try:
            high_risk_skus = pd.read_csv('outputs/high_risk_skus_warranty.csv')
        except:
            high_risk_skus = None
            
        return rma_returns, skus, sites, predictions, vendor_risk, category_risk, high_risk_skus
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None, None, None, None, None, None

@st.cache_resource
def load_model():
    """Load trained warranty prediction model"""
    try:
        model = WarrantyPredictor.load('models/warranty_predictor.pkl')
        return model
    except Exception as e:
        st.error(f"Could not load trained model: {e}")
        st.info("Please run the warranty prediction notebook to train and save the model first.")
        st.stop()
        return None

def create_kpi_metrics(rma_returns, predictions):
    """Display KPI metrics"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_rmas = len(rma_returns)
        st.metric("Total RMAs", f"{total_rmas:,}")
    
    with col2:
        warranty_rate = rma_returns['under_warranty'].mean()
        st.metric("Warranty Return Rate", f"{warranty_rate:.1%}")
    
    with col3:
        unique_skus = rma_returns['sku_id'].nunique()
        st.metric("Unique SKUs", f"{unique_skus:,}")
    
    with col4:
        if predictions is not None:
            high_risk = (predictions['warranty_probability'] > 0.75).sum()
            st.metric("High Risk Returns", f"{high_risk:,}")
        else:
            st.metric("High Risk Returns", "N/A")

def plot_warranty_distribution(rma_returns):
    """Plot warranty return distribution"""
    warranty_counts = rma_returns['under_warranty'].value_counts()
    
    fig = go.Figure(data=[
        go.Bar(
            x=['Not Under Warranty', 'Under Warranty'],
            y=[warranty_counts.get(False, 0), warranty_counts.get(True, 0)],
            marker_color=['#ff7f0e', '#1f77b4'],
            text=[warranty_counts.get(False, 0), warranty_counts.get(True, 0)],
            textposition='auto'
        )
    ])
    
    fig.update_layout(
        title="Warranty Return Distribution",
        xaxis_title="Status",
        yaxis_title="Count",
        height=400
    )
    
    return fig

def plot_reason_code_analysis(rma_returns):
    """Plot warranty returns by reason code"""
    reason_data = pd.crosstab(rma_returns['reason_code'], rma_returns['under_warranty'])
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='Not Under Warranty',
        x=reason_data.index,
        y=reason_data[False] if False in reason_data.columns else [0] * len(reason_data),
        marker_color='#ff7f0e'
    ))
    fig.add_trace(go.Bar(
        name='Under Warranty',
        x=reason_data.index,
        y=reason_data[True] if True in reason_data.columns else [0] * len(reason_data),
        marker_color='#1f77b4'
    ))
    
    fig.update_layout(
        title="Warranty Status by Failure Reason",
        xaxis_title="Reason Code",
        yaxis_title="Count",
        barmode='stack',
        height=400
    )
    
    return fig

def plot_vendor_risk(vendor_risk):
    """Plot vendor risk analysis"""
    if vendor_risk is None:
        return None
    
    fig = px.bar(
        vendor_risk.sort_values('warranty_rate', ascending=True),
        x='warranty_rate',
        y='vendor',
        orientation='h',
        title="Vendor Warranty Return Rates",
        labels={'warranty_rate': 'Warranty Return Rate', 'vendor': 'Vendor'},
        color='warranty_rate',
        color_continuous_scale='RdYlGn_r'
    )
    
    fig.update_layout(height=400)
    return fig

def plot_category_risk(category_risk):
    """Plot category risk analysis"""
    if category_risk is None:
        return None
    
    fig = px.bar(
        category_risk.sort_values('warranty_rate', ascending=True),
        x='warranty_rate',
        y='category',
        orientation='h',
        title="Product Category Warranty Return Rates",
        labels={'warranty_rate': 'Warranty Return Rate', 'category': 'Category'},
        color='warranty_rate',
        color_continuous_scale='RdYlGn_r'
    )
    
    fig.update_layout(height=500)
    return fig

def plot_risk_distribution(predictions):
    """Plot probability distribution"""
    if predictions is None:
        return None
    
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=predictions['warranty_probability'],
        nbinsx=50,
        marker_color='#1f77b4',
        name='Probability Distribution'
    ))
    
    fig.update_layout(
        title="Warranty Return Probability Distribution",
        xaxis_title="Predicted Probability",
        yaxis_title="Count",
        height=400
    )
    
    return fig

def plot_temporal_trends(rma_returns):
    """Plot temporal trends"""
    rma_returns['rma_date'] = pd.to_datetime(rma_returns['rma_date'])
    rma_returns['year_month'] = rma_returns['rma_date'].dt.to_period('M').astype(str)
    
    monthly_data = rma_returns.groupby(['year_month', 'under_warranty']).size().reset_index(name='count')
    
    fig = px.line(
        monthly_data,
        x='year_month',
        y='count',
        color='under_warranty',
        title="Monthly RMA Trends",
        labels={'year_month': 'Month', 'count': 'Count', 'under_warranty': 'Under Warranty'}
    )
    
    fig.update_layout(height=400)
    fig.update_xaxes(tickangle=45)
    
    return fig

def sku_prediction_tool(skus, vendor_risk, category_risk, model):
    """Interactive SKU risk prediction tool"""
    st.subheader("🔍 SKU Risk Assessment Tool")
    st.write("Enter SKU characteristics to predict warranty return probability using trained ML model")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        vendor = st.selectbox("Vendor", options=sorted(skus['vendor'].unique()))
        category = st.selectbox("Category", options=sorted(skus['category'].unique()))
        technology = st.selectbox("Technology", options=sorted(skus['technology'].unique()))
    
    with col2:
        unit_cost = st.number_input("Unit Cost (USD)", min_value=0.0, value=500.0, step=50.0)
        unit_weight = st.number_input("Unit Weight (kg)", min_value=0.0, value=10.0, step=1.0)
        unit_volume = st.number_input("Unit Volume (m³)", min_value=0.0, value=0.1, step=0.01)
    
    with col3:
        lead_time = st.number_input("Lead Time (days)", min_value=0, value=30, step=5)
        sku_rma_count = st.number_input("Historical RMA Count", min_value=0, value=5, step=1)
        sku_warranty_rate = st.slider("Historical Warranty Rate", 0.0, 1.0, 0.7, 0.05)
        reason_code = st.selectbox("Reason Code", options=['DOA', 'Defective', 'Firmware', 'Mechanical Damage', 'Performance'])
        region = st.selectbox("Site Region", options=['APAC', 'Americas', 'EMEA'])
        site_type = st.selectbox("Site Type", options=['Cell Site', 'Data Center', 'Integration Center'])
    
    if st.button("Predict Warranty Risk", type="primary"):
        input_data = pd.DataFrame({
            'vendor': [vendor],
            'category': [category],
            'technology': [technology],
            'unit_weight_kg': [unit_weight],
            'unit_volume_m3': [unit_volume],
            'std_cost_usd': [unit_cost],
            'supplier_nominal_lead_time_days': [lead_time],
            'cost_weight_ratio': [unit_cost / (unit_weight + 0.1)],
            'cost_volume_ratio': [unit_cost / (unit_volume + 0.01)],
            'weight_volume_density': [unit_weight / (unit_volume + 0.01)],
            'is_5g': [1 if '5G' in technology else 0],
            'is_ran': [1 if category == 'RAN' else 0],
            'is_core': [1 if category == 'Core' else 0],
            
            'region': [region],
            'country': ['Unknown'],
            'site_type': [site_type],
            'is_urban': [1 if site_type == 'Data Center' else 0],
            'is_remote': [1 if site_type == 'Cell Site' else 0],
            
            'reason_code': [reason_code],
            
            'sku_warranty_rate': [sku_warranty_rate],
            'sku_total_rmas': [sku_rma_count],
            'sku_rma_span_days': [365],
            'sku_rma_frequency': [sku_rma_count / 365 if sku_rma_count > 0 else 0],
            'sku_rma_velocity': [sku_rma_count / 12 if sku_rma_count > 0 else 0],
            
            'site_warranty_rate': [0.70],
            'site_total_rmas': [50],
            
            'vendor_warranty_rate': [0.70],
            'vendor_rma_count': [100],
            'category_warranty_rate': [0.70],
            'category_rma_count': [100],
            'technology_warranty_rate': [0.70],
            'technology_rma_count': [100],
            'reason_warranty_rate': [0.71],
            'reason_count': [100],
            
            'rma_year': [2024],
            'rma_month': [11],
            'rma_quarter': [4],
            'rma_day_of_week': [1],
            'rma_day_of_year': [326],
            'rma_week_of_year': [47],
            
            'vendor_category_risk': [0.49],
            'vendor_technology_risk': [0.49],
            'sku_site_risk': [0.49],
        })
        
        if vendor_risk is not None and vendor in vendor_risk['vendor'].values:
            vendor_row = vendor_risk[vendor_risk['vendor'] == vendor].iloc[0]
            input_data.loc[0, 'vendor_warranty_rate'] = vendor_row['warranty_rate']
            input_data.loc[0, 'vendor_rma_count'] = vendor_row['total_rmas']
        
        if category_risk is not None and category in category_risk['category'].values:
            category_row = category_risk[category_risk['category'] == category].iloc[0]
            input_data.loc[0, 'category_warranty_rate'] = category_row['warranty_rate']
            input_data.loc[0, 'category_rma_count'] = category_row['total_rmas']
        
        input_data.loc[0, 'vendor_category_risk'] = input_data.loc[0, 'vendor_warranty_rate'] * input_data.loc[0, 'category_warranty_rate']
        input_data.loc[0, 'vendor_technology_risk'] = input_data.loc[0, 'vendor_warranty_rate'] * input_data.loc[0, 'technology_warranty_rate']
        input_data.loc[0, 'sku_site_risk'] = input_data.loc[0, 'sku_warranty_rate'] * input_data.loc[0, 'site_warranty_rate']
        
        _, probabilities = model.predict(input_data)
        predicted_prob = probabilities[0]
        
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Predicted Probability", f"{predicted_prob:.1%}")
        
        with col2:
            risk_level = "🔴 HIGH" if predicted_prob > 0.75 else "🟡 MEDIUM" if predicted_prob > 0.65 else "🟢 LOW"
            st.metric("Risk Level", risk_level)
        
        with col3:
            recommendation = "Review carefully" if predicted_prob > 0.75 else "Monitor" if predicted_prob > 0.65 else "Standard process"
            st.metric("Recommendation", recommendation)
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=predicted_prob * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Warranty Return Probability"},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 65], 'color': "lightgreen"},
                    {'range': [65, 75], 'color': "yellow"},
                    {'range': [75, 100], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 75
                }
            }
        ))
        
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

def main():
    st.title("🔧 Warranty Return Prediction Dashboard")
    st.markdown("### Predict and analyze SKU warranty return probability")
    
    with st.spinner("Loading data..."):
        rma_returns, skus, sites, predictions, vendor_risk, category_risk, high_risk_skus = load_data()
    
    if rma_returns is None:
        st.error("Failed to load data. Please ensure data files are in the correct location.")
        return
    
    with st.spinner("Loading ML model..."):
        model = load_model()
    
    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["📊 Overview", "📈 Risk Analysis", "🔍 SKU Prediction", "📋 High-Risk SKUs", "💡 Recommendations"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Model Performance")
    st.sidebar.markdown("*Temporal Split (Production)*")
    st.sidebar.metric("ROC-AUC Score", "0.71-0.72")
    st.sidebar.metric("Accuracy", "78-79%")
    st.sidebar.metric("Base Rate", "70.4%")
    
    st.sidebar.markdown("---")
    st.sidebar.info(
        "**About**: This dashboard uses machine learning to predict warranty return "
        "probability. Model trained with **temporal validation** (no data leakage) "
        "on 40K RMA records with 43 engineered features from star schema."
    )
    
    if page == "📊 Overview":
        st.header("Overview")
        
        create_kpi_metrics(rma_returns, predictions)
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig1 = plot_warranty_distribution(rma_returns)
            st.plotly_chart(fig1, use_container_width=True)
            
            fig3 = plot_temporal_trends(rma_returns)
            st.plotly_chart(fig3, use_container_width=True)
        
        with col2:
            fig2 = plot_reason_code_analysis(rma_returns)
            st.plotly_chart(fig2, use_container_width=True)
            
            if predictions is not None:
                fig4 = plot_risk_distribution(predictions)
                st.plotly_chart(fig4, use_container_width=True)
    
    elif page == "📈 Risk Analysis":
        st.header("Risk Analysis")
        
        tab1, tab2, tab3 = st.tabs(["Vendor Risk", "Category Risk", "Technology Risk"])
        
        with tab1:
            if vendor_risk is not None:
                st.subheader("Vendor Performance Analysis")
                fig = plot_vendor_risk(vendor_risk)
                st.plotly_chart(fig, use_container_width=True)
                
                st.dataframe(
                    vendor_risk.sort_values('warranty_rate', ascending=False),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("Vendor risk data not available. Run the model notebook first.")
        
        with tab2:
            if category_risk is not None:
                st.subheader("Product Category Analysis")
                fig = plot_category_risk(category_risk)
                st.plotly_chart(fig, use_container_width=True)
                
                st.dataframe(
                    category_risk.sort_values('warranty_rate', ascending=False),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("Category risk data not available. Run the model notebook first.")
        
        with tab3:
            st.subheader("Technology Generation Analysis")
            
            # Try to load from outputs first, fallback to calculation
            try:
                tech_risk = pd.read_csv('outputs/technology_warranty_risk.csv')
                tech_summary = tech_risk[['technology', 'warranty_rate', 'total_rmas']].copy()
                tech_summary.columns = ['Technology', 'Warranty Rate', 'Total RMAs']
            except:
                tech_data = rma_returns.merge(skus[['sku_id', 'technology']], on='sku_id', how='left')
                tech_summary = tech_data.groupby('technology')['under_warranty'].agg(['mean', 'count']).reset_index()
                tech_summary.columns = ['Technology', 'Warranty Rate', 'Total RMAs']
            
            fig = px.bar(
                tech_summary,
                x='Technology',
                y='Warranty Rate',
                title="Warranty Return Rate by Technology",
                color='Warranty Rate',
                color_continuous_scale='RdYlGn_r'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(tech_summary, use_container_width=True, hide_index=True)
    
    elif page == "🔍 SKU Prediction":
        st.header("SKU Prediction Tool")
        sku_prediction_tool(skus, vendor_risk, category_risk, model)
    
    elif page == "📋 High-Risk SKUs":
        st.header("High-Risk SKUs")
        
        if high_risk_skus is not None:
            st.write(f"**Top {len(high_risk_skus)} high-risk SKUs requiring attention**")
            
            high_risk_skus_display = high_risk_skus.copy()
            high_risk_skus_display['Risk Level'] = high_risk_skus_display['avg_warranty_prob'].apply(
                lambda x: '🔴 Critical' if x > 0.8 else '🟠 High' if x > 0.7 else '🟡 Medium'
            )
            
            st.dataframe(
                high_risk_skus_display.head(20),
                use_container_width=True,
                hide_index=True
            )
            
            csv = high_risk_skus.to_csv(index=False)
            st.download_button(
                label="📥 Download Full High-Risk SKU List",
                data=csv,
                file_name="high_risk_skus.csv",
                mime="text/csv"
            )
            
            st.subheader("Risk Distribution by Vendor")
            vendor_counts = high_risk_skus['vendor'].value_counts().head(10)
            fig = px.bar(
                x=vendor_counts.index,
                y=vendor_counts.values,
                labels={'x': 'Vendor', 'y': 'High-Risk SKU Count'},
                title="Top 10 Vendors with High-Risk SKUs"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("High-risk SKU data not available. Run the model notebook first.")
    
    elif page == "💡 Recommendations":
        st.header("Business Recommendations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 Supplier Quality Management")
            st.markdown("""
            - Focus quality audits on vendors with highest warranty return rates
            - Negotiate warranty terms and quality guarantees with high-risk suppliers
            - Consider alternative suppliers for consistently problematic SKUs
            - Implement vendor scorecards based on warranty performance
            """)
            
            st.subheader("📦 Inventory & Financial Planning")
            st.markdown("""
            - Increase warranty reserve allocations for high-risk SKU categories
            - Maintain higher safety stock for SKUs with low warranty return probability
            - Factor warranty costs into total cost of ownership calculations
            - Adjust pricing strategies based on predicted warranty exposure
            """)
            
            st.subheader("🔬 Product Strategy")
            st.markdown("""
            - Prioritize investment in technology/categories with lower warranty rates
            - Design preventive maintenance programs for high-risk product categories
            - Implement enhanced testing for SKUs with high predicted warranty probability
            - Collaborate with R&D to address recurring failure patterns
            """)
        
        with col2:
            st.subheader("⚙️ Operational Excellence")
            st.markdown("""
            - Develop reason-code specific action plans (e.g., DOA vs firmware issues)
            - Train site teams on proper handling of high-risk SKUs
            - Implement early warning systems for SKUs trending toward higher warranty rates
            - Create fast-track RMA processes for critical items
            """)
            
            st.subheader("📊 Proactive Monitoring")
            st.markdown("""
            - Use this model to score new SKUs before procurement
            - Monitor warranty probability trends monthly to identify emerging issues
            - Create dashboards for stakeholders showing real-time warranty risk
            - Set up automated alerts for SKUs crossing risk thresholds
            """)
            
            st.subheader("🤝 Continuous Improvement")
            st.markdown("""
            - Regularly retrain the model with new RMA data
            - Conduct root cause analysis on top warranty drivers
            - Share insights across procurement, engineering, and operations teams
            - Track KPIs: warranty rate reduction, cost savings, supplier performance
            """)
        
        st.markdown("---")
        st.success("""
        **Implementation Priority**: Start with high-risk SKUs and vendors. Quick wins include:
        1. Review top 20 high-risk SKUs with procurement
        2. Initiate quality discussions with top 3 problematic vendors
        3. Adjust warranty reserves for high-risk categories
        4. Set up monthly monitoring dashboard
        """)

if __name__ == "__main__":
    main()
