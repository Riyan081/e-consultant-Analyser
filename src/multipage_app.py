"""
Multi-Page eConsultation Analyzer Application
Combines main analysis interface with live dashboard and advanced features
"""

import streamlit as st
from pathlib import Path
import sys

# Add the src directory to path to import our modules
sys.path.append(str(Path(__file__).parent))

# Page configuration
st.set_page_config(
    page_title="eConsultation Analyzer",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    """Main application with page navigation"""
    
    # Sidebar navigation
    st.sidebar.title("🏛️ eConsultation Analyzer")
    
    # Page selection
    page = st.sidebar.selectbox(
        "Navigate to:",
        ["🏠 Home & Analysis", "📊 Live Dashboard", "🧠 Advanced Analytics", "📈 Data Explorer", "🚀 Ultimate Analysis"],
        index=0
    )
    
    # Route to different pages
    if page == "🏠 Home & Analysis":
        from streamlit_app import main as analysis_main
        analysis_main()
        
    elif page == "📊 Live Dashboard":
        from live_dashboard import create_live_dashboard
        create_live_dashboard()
        
    elif page == "🧠 Advanced Analytics":
        show_advanced_analytics()
        
    elif page == "📈 Data Explorer":
        show_data_explorer()
    
    elif page == "🚀 Ultimate Analysis":
        show_ultimate_analysis()

def show_advanced_analytics():
    """Show advanced analytics page"""
    st.title("🧠 Advanced Analytics")
    st.markdown("**AI-Powered Deep Insights & Machine Learning Analysis**")
    
    from advanced_analytics import advanced_analyzer
    
    # File upload for advanced analysis
    uploaded_file = st.file_uploader(
        "Upload data for advanced analysis",
        type=['csv', 'json', 'xlsx'],
        help="Upload consultation data for topic modeling, clustering, and network analysis"
    )
    
    if uploaded_file:
        import pandas as pd
        import json
        
        # Load data
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith('.json'):
            data = json.load(uploaded_file)
            if isinstance(data, list):
                df = pd.DataFrame(data)
            else:
                df = pd.DataFrame([data])
        else:  # Excel
            df = pd.read_excel(uploaded_file)
        
        st.success(f"Loaded {len(df)} records successfully!")
        
        # Convert DataFrame to list of dictionaries
        comments_data = df.to_dict('records')
        
        # Analysis options
        st.subheader("🎯 Analysis Options")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            do_topic_modeling = st.checkbox("🔍 Topic Modeling", value=True)
            n_topics = st.slider("Number of topics", 3, 10, 5)
            
        with col2:
            do_clustering = st.checkbox("📊 Comment Clustering", value=True)
            clustering_method = st.selectbox("Method", ["auto", "kmeans", "dbscan"])
            
        with col3:
            do_network = st.checkbox("🕸️ Stakeholder Network", value=True)
            do_trends = st.checkbox("📈 Temporal Trends", value=True)
        
        if st.button("🚀 Run Advanced Analysis", type="primary"):
            with st.spinner("Running advanced AI analysis... This may take a few minutes."):
                
                # Topic Modeling
                if do_topic_modeling:
                    st.subheader("🔍 Topic Modeling Results")
                    texts = [str(row.get('comment', '')) for row in comments_data if row.get('comment')]
                    
                    if texts:
                        topic_results = advanced_analyzer.perform_topic_modeling(texts, n_topics=n_topics)
                        
                        if 'topics' in topic_results:
                            for i, topic in enumerate(topic_results['topics']):
                                with st.expander(f"Topic {i+1}: {', '.join(topic['dominant_words'][:3])}"):
                                    words_str = ", ".join([f"{word} ({weight:.3f})" for word, weight in topic['words'][:8]])
                                    st.write(f"**Key terms:** {words_str}")
                        else:
                            st.error(f"Topic modeling failed: {topic_results.get('error', 'Unknown error')}")
                
                # Clustering
                if do_clustering:
                    st.subheader("📊 Comment Clustering")
                    texts = [str(row.get('comment', '')) for row in comments_data if row.get('comment')]
                    
                    if texts:
                        cluster_results = advanced_analyzer.perform_comment_clustering(
                            texts, method=clustering_method
                        )
                        
                        if 'clusters' in cluster_results:
                            st.metric("Clusters Found", cluster_results['n_clusters'])
                            
                            for cluster_id, cluster_info in cluster_results['clusters'].items():
                                with st.expander(f"Cluster {cluster_id} ({cluster_info['size']} comments)"):
                                    st.write(f"**Representative terms:** {', '.join(cluster_info['representative_terms'][:10])}")
                                    st.write("**Sample comments:**")
                                    for sample in cluster_info['sample_comments']:
                                        st.write(f"• {sample[:200]}...")
                        else:
                            st.error(f"Clustering failed: {cluster_results.get('error', 'Unknown error')}")
                
                # Temporal Trends
                if do_trends and any('timestamp' in str(row).lower() for row in comments_data):
                    st.subheader("📈 Temporal Trends")
                    trend_results = advanced_analyzer.analyze_temporal_trends(comments_data)
                    
                    if 'daily_counts' in trend_results:
                        import plotly.express as px
                        
                        daily_data = trend_results['daily_counts']
                        dates = list(daily_data.keys())
                        counts = list(daily_data.values())
                        
                        fig = px.line(x=dates, y=counts, title="Comments Over Time")
                        fig.update_xaxes(title="Date")
                        fig.update_yaxes(title="Number of Comments")
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Show anomalies
                        if trend_results.get('anomalies'):
                            st.subheader("⚠️ Anomalies Detected")
                            for anomaly in trend_results['anomalies'][:5]:
                                st.warning(f"📅 {anomaly['date']}: {anomaly['count']} comments (expected ~{anomaly['expected']:.1f})")
                    else:
                        st.error(f"Trend analysis failed: {trend_results.get('error', 'Unknown error')}")
                
                # Network Analysis
                if do_network:
                    st.subheader("🕸️ Stakeholder Network")
                    network_results = advanced_analyzer.generate_stakeholder_network(comments_data)
                    
                    if 'network_stats' in network_results:
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Nodes (Stakeholders)", network_results['network_stats']['nodes'])
                        with col2:
                            st.metric("Connections", network_results['network_stats']['edges'])
                        with col3:
                            st.metric("Density", f"{network_results['network_stats']['density']:.3f}")
                        
                        # Top connected stakeholders
                        if network_results.get('top_connected_stakeholders'):
                            st.subheader("🔗 Most Connected Stakeholders")
                            for stakeholder, centrality in network_results['top_connected_stakeholders']:
                                st.write(f"• **{stakeholder}**: {centrality:.3f}")
                    else:
                        st.error(f"Network analysis failed: {network_results.get('error', 'Unknown error')}")
                
                st.success("✅ Advanced analysis completed!")

def show_data_explorer():
    """Show interactive data exploration page"""
    st.title("📈 Interactive Data Explorer")
    st.markdown("**Explore consultation data with advanced filtering and visualization**")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload data to explore",
        type=['csv', 'json', 'xlsx'],
        help="Upload consultation data for interactive exploration"
    )
    
    if uploaded_file:
        import pandas as pd
        import plotly.express as px
        import plotly.graph_objects as go
        
        # Load data
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith('.json'):
            data = json.load(uploaded_file)
            if isinstance(data, list):
                df = pd.DataFrame(data)
            else:
                df = pd.DataFrame([data])
        else:
            df = pd.read_excel(uploaded_file)
        
        st.success(f"📊 Loaded {len(df)} records with {len(df.columns)} columns")
        
        # Show data overview
        with st.expander("📋 Data Overview"):
            st.dataframe(df.head())
            st.write("**Column Summary:**")
            for col in df.columns:
                unique_vals = df[col].nunique() if df[col].dtype == 'object' else 'N/A'
                st.write(f"• **{col}**: {df[col].dtype}, {unique_vals} unique values")
        
        # Filters
        st.subheader("🔍 Data Filters")
        
        filters = {}
        filter_cols = st.columns(min(3, len(df.columns)))
        
        for i, col in enumerate(df.columns[:3]):
            with filter_cols[i]:
                if df[col].dtype == 'object' and df[col].nunique() < 50:
                    unique_vals = ['All'] + sorted(df[col].unique().tolist())
                    selected = st.selectbox(f"Filter by {col}", unique_vals)
                    if selected != 'All':
                        filters[col] = selected
        
        # Apply filters
        filtered_df = df.copy()
        for col, value in filters.items():
            filtered_df = filtered_df[filtered_df[col] == value]
        
        st.write(f"**Showing {len(filtered_df)} records after filtering**")
        
        # Visualizations
        st.subheader("📊 Interactive Visualizations")
        
        viz_type = st.selectbox(
            "Choose visualization type:",
            ["Bar Chart", "Line Chart", "Scatter Plot", "Histogram", "Box Plot"]
        )
        
        # Select columns for visualization
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        col1, col2 = st.columns(2)
        
        with col1:
            if viz_type in ["Bar Chart", "Histogram"]:
                x_col = st.selectbox("X-axis", categorical_cols if categorical_cols else df.columns.tolist())
            else:
                x_col = st.selectbox("X-axis", df.columns.tolist())
        
        with col2:
            if viz_type != "Histogram":
                y_col = st.selectbox("Y-axis", numeric_cols if numeric_cols else df.columns.tolist())
        
        # Generate visualization
        try:
            if viz_type == "Bar Chart" and x_col:
                if len(filtered_df) > 0:
                    value_counts = filtered_df[x_col].value_counts().head(20)
                    fig = px.bar(x=value_counts.index, y=value_counts.values, 
                               title=f"Distribution of {x_col}")
                    fig.update_xaxes(title=x_col)
                    fig.update_yaxes(title="Count")
                    st.plotly_chart(fig, use_container_width=True)
            
            elif viz_type == "Line Chart" and x_col and y_col:
                if len(filtered_df) > 0:
                    fig = px.line(filtered_df, x=x_col, y=y_col, title=f"{y_col} vs {x_col}")
                    st.plotly_chart(fig, use_container_width=True)
            
            elif viz_type == "Scatter Plot" and x_col and y_col:
                if len(filtered_df) > 0:
                    color_col = st.selectbox("Color by (optional)", ['None'] + categorical_cols)
                    color_by = None if color_col == 'None' else color_col
                    
                    fig = px.scatter(filtered_df, x=x_col, y=y_col, color=color_by,
                                   title=f"{y_col} vs {x_col}")
                    st.plotly_chart(fig, use_container_width=True)
            
            elif viz_type == "Histogram" and x_col:
                if len(filtered_df) > 0:
                    fig = px.histogram(filtered_df, x=x_col, title=f"Distribution of {x_col}")
                    st.plotly_chart(fig, use_container_width=True)
            
            elif viz_type == "Box Plot" and x_col and y_col:
                if len(filtered_df) > 0:
                    fig = px.box(filtered_df, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
                    st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Could not create visualization: {str(e)}")
        
        # Data table
        if st.checkbox("📋 Show filtered data table"):
            st.dataframe(filtered_df)
        
        # Download filtered data
        if len(filtered_df) > 0:
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="💾 Download Filtered Data",
                data=csv,
                file_name="filtered_consultation_data.csv",
                mime="text/csv"
            )

def show_ultimate_analysis():
    """Ultimate Analysis page with ALL features consolidated"""
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import numpy as np
    import json
    import io
    from datetime import datetime, timedelta
    import time
    import zipfile
    
    # Import modules
    try:
        from econsultation_analyzer import analyze_econsultation_file
        from advanced_analytics import AdvancedAnalyzer
        from ai_assistant import consultation_chatbot
    except ImportError as e:
        st.error(f"Import error: {e}")
        return
    
    # Ultimate CSS styling
    st.markdown("""
    <style>
    /* Hero section */
    .ultimate-hero {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 8px 16px rgba(0,0,0,0.2);
    }
    
    /* Feature cards */
    .ultimate-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        margin: 1rem 0;
        border-left: 5px solid #667eea;
    }
    
    /* Comment cards */
    .comment-positive {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    
    .comment-negative {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    
    .comment-neutral {
        background-color: #e2e3e5;
        border-left: 5px solid #6c757d;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    
    /* Importance indicators */
    .importance-high {
        background: linear-gradient(90deg, #dc3545 0%, #c82333 100%);
        color: white;
        padding: 0.3rem 0.6rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    
    .importance-medium {
        background: linear-gradient(90deg, #ffc107 0%, #e0a800 100%);
        color: white;
        padding: 0.3rem 0.6rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    
    .importance-low {
        background: linear-gradient(90deg, #28a745 0%, #1e7e34 100%);
        color: white;
        padding: 0.3rem 0.6rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Initialize session state for ultimate features
    if 'ultimate_analysis_results' not in st.session_state:
        st.session_state.ultimate_analysis_results = {}
    if 'ultimate_uploaded_files' not in st.session_state:
        st.session_state.ultimate_uploaded_files = {}
    if 'ultimate_chat_messages' not in st.session_state:
        st.session_state.ultimate_chat_messages = [
            {"role": "assistant", "content": "🚀 Welcome to Ultimate Analysis! I can help with advanced insights, top comments analysis, and comprehensive reporting!"}
        ]
    
    # Hero section
    st.markdown("""
    <div class="ultimate-hero">
        <h1>🚀 ULTIMATE Analysis Center</h1>
        <h3>🏛️ Complete Consultation Analysis with ALL Advanced Features</h3>
        <p>👍👎 Best/Worst Comments • 🤖 Smart AI Assistant • 📊 Advanced Analytics • 📈 Live Monitoring</p>
        <h4>✨ EVERYTHING IN ONE PLACE ✨</h4>
    </div>
    """, unsafe_allow_html=True)
    
    # Ultimate navigation tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "🏠 Upload & Analysis",
        "👍👎 Best & Worst Comments", 
        "💬 All Comments Browser",
        "📊 Advanced ML Analytics",
        "🤖 AI Assistant Chat",
        "📈 Live Monitoring",
        "📄 Ultimate Reports"
    ])
    
    with tab1:
        st.markdown("## 🏠 Upload & Comprehensive Analysis")
        
        # File upload with demo option
        col1, col2 = st.columns([3, 1])
        
        with col1:
            uploaded_files = st.file_uploader(
                "📂 Upload Your Consultation Files",
                type=['csv', 'json', 'xlsx', 'txt'],
                accept_multiple_files=True,
                help="Support for CSV, JSON, Excel, and text files"
            )
        
        with col2:
            if st.button("🎮 Try Demo Data"):
                # Load demo data
                demo_filename = "ultimate_demo.csv"
                demo_comments = [
                    {"comment": "I absolutely love this new policy proposal. It's exactly what we needed!", "category": "Policy", "stakeholder": "Citizen", "rating": 5},
                    {"comment": "This is terrible. It will destroy our businesses and hurt families.", "category": "Economic", "stakeholder": "Business Owner", "rating": 1},
                    {"comment": "The proposal seems reasonable but needs more implementation details.", "category": "Implementation", "stakeholder": "Expert", "rating": 3},
                    {"comment": "Excellent work by the government team. Very well thought out!", "category": "General", "stakeholder": "Academic", "rating": 5},
                    {"comment": "I'm concerned about environmental impact not being addressed.", "category": "Environment", "stakeholder": "Activist", "rating": 2},
                    {"comment": "Great initiative! This will help so many people in our community.", "category": "Social", "stakeholder": "NGO", "rating": 5},
                    {"comment": "I strongly oppose this. Lacks proper stakeholder consultation.", "category": "Process", "stakeholder": "Industry Rep", "rating": 1},
                    {"comment": "Positive step but funding mechanism needs clarification.", "category": "Financial", "stakeholder": "Analyst", "rating": 4},
                    {"comment": "Timeline is too rushed. Need more time to evaluate impacts.", "category": "Timeline", "stakeholder": "Consultant", "rating": 2},
                    {"comment": "Mixed feelings - has both advantages and disadvantages to consider.", "category": "General", "stakeholder": "Independent", "rating": 3}
                ]
                
                st.session_state.ultimate_uploaded_files[demo_filename] = {
                    'data': demo_comments,
                    'upload_time': datetime.now(),
                    'size': len(str(demo_comments)),
                    'type': 'demo_data'
                }
                st.success("🎮 Demo data loaded! Click 'Analyze Now' below.")
        
        # Process uploaded files
        if uploaded_files:
            for file in uploaded_files:
                if file.name not in st.session_state.ultimate_uploaded_files:
                    st.session_state.ultimate_uploaded_files[file.name] = {
                        'file': file,
                        'upload_time': datetime.now(),
                        'size': len(file.getvalue()),
                        'type': file.type
                    }
        
        # Show uploaded files
        if st.session_state.ultimate_uploaded_files:
            st.markdown("### 📋 Your Files")
            
            for filename, file_info in st.session_state.ultimate_uploaded_files.items():
                with st.expander(f"📄 {filename}", expanded=True):
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        if file_info['type'] == 'demo_data':
                            st.metric("📊 Type", "Demo Data")
                        else:
                            st.metric("📊 Size", f"{file_info['size']:,} bytes")
                    
                    with col2:
                        st.metric("⏰ Uploaded", file_info['upload_time'].strftime('%H:%M'))
                    
                    with col3:
                        analysis_status = "✅ Complete" if filename in st.session_state.ultimate_analysis_results else "⏳ Pending"
                        st.metric("📈 Status", analysis_status)
                    
                    with col4:
                        if st.button(f"🚀 Analyze Now", key=f"ultimate_analyze_{filename}"):
                            # Comprehensive analysis
                            with st.spinner(f"🤖 Running ultimate analysis on {filename}..."):
                                try:
                                    # Handle demo data
                                    if file_info['type'] == 'demo_data':
                                        demo_df = pd.DataFrame(file_info['data'])
                                        temp_path = f"temp_ultimate_{filename}"
                                        demo_df.to_csv(temp_path, index=False)
                                    else:
                                        temp_path = f"temp_ultimate_{filename}"
                                        with open(temp_path, "wb") as f:
                                            f.write(file_info['file'].getvalue())
                                    
                                    # Run comprehensive analysis
                                    results = analyze_econsultation_file(
                                        temp_path,
                                        output_dir="output/ultimate_analysis",
                                        use_transformer=True,
                                        export_formats=['json', 'csv']
                                    )
                                    
                                    # Store results
                                    st.session_state.ultimate_analysis_results[filename] = results
                                    
                                    # Clean up
                                    import os
                                    if os.path.exists(temp_path):
                                        os.remove(temp_path)
                                    
                                    st.success(f"✅ Ultimate analysis completed for {filename}!")
                                    st.balloons()
                                    
                                    # Quick preview
                                    sentiment_stats = results.get('sentiment_analysis', {}).get('overall_statistics', {})
                                    sentiment_dist = sentiment_stats.get('sentiment_distribution', {}).get('ensemble', {})
                                    total_comments = results.get('total_comments', 0)
                                    
                                    col1, col2, col3 = st.columns(3)
                                    with col1:
                                        pos_pct = sentiment_dist.get('positive', {}).get('percentage', 0)
                                        st.metric("😊 Positive", f"{pos_pct:.1f}%")
                                    with col2:
                                        neg_pct = sentiment_dist.get('negative', {}).get('percentage', 0)
                                        st.metric("😠 Negative", f"{neg_pct:.1f}%")
                                    with col3:
                                        st.metric("📊 Total", total_comments)
                                    
                                except Exception as e:
                                    st.error(f"❌ Analysis failed: {str(e)}")
    
    with tab2:
        st.markdown("## 👍👎 Best & Worst Comments Analysis")
        
        if not st.session_state.ultimate_analysis_results:
            st.warning("⚠️ Please analyze a file first in the Upload tab!")
        else:
            # File selector
            selected_file = st.selectbox(
                "📁 Select analyzed file:",
                list(st.session_state.ultimate_analysis_results.keys()),
                key="best_worst_ultimate"
            )
            
            if selected_file:
                results = st.session_state.ultimate_analysis_results[selected_file]
                individual_results = results.get('sentiment_analysis', {}).get('individual_results', [])
                
                # Get top positive and negative comments
                positive_comments = []
                negative_comments = []
                
                for result in individual_results:
                    ensemble = result.get('ensemble', {})
                    sentiment = ensemble.get('sentiment', '').lower()
                    confidence = ensemble.get('confidence', 0)
                    text = result.get('text', '')
                    
                    # Calculate importance score
                    importance = confidence * 10
                    if len(text) > 100:
                        importance += 1
                    if len(text) > 200:
                        importance += 2
                    
                    if sentiment == 'positive':
                        reason = "Strong positive endorsement" if confidence > 0.8 else "Good positive feedback"
                        positive_comments.append({
                            'text': text,
                            'confidence': confidence,
                            'importance': importance,
                            'reason': reason
                        })
                    elif sentiment == 'negative':
                        reason = "High-confidence negative - needs immediate attention" if confidence > 0.8 else "Strong concerns raised"
                        negative_comments.append({
                            'text': text,
                            'confidence': confidence,
                            'importance': importance,
                            'reason': reason
                        })
                
                # Sort by importance
                positive_comments.sort(key=lambda x: x['importance'], reverse=True)
                negative_comments.sort(key=lambda x: x['importance'], reverse=True)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### 👍 Top 5 BEST Comments")
                    st.markdown("*People who strongly support this*")
                    
                    for i, comment in enumerate(positive_comments[:5], 1):
                        st.markdown(f"""
                        <div class="comment-positive">
                            <h4>👍 #{i} (Confidence: {comment['confidence']:.2f})</h4>
                            <p>{comment['text']}</p>
                            <small>✅ <strong>Why it's important:</strong> {comment['reason']}</small>
                        </div>
                        """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown("### 👎 Top 5 WORST Comments")
                    st.markdown("*People with serious concerns*")
                    
                    for i, comment in enumerate(negative_comments[:5], 1):
                        st.markdown(f"""
                        <div class="comment-negative">
                            <h4>👎 #{i} (Confidence: {comment['confidence']:.2f})</h4>
                            <p>{comment['text']}</p>
                            <small>⚠️ <strong>Why it needs attention:</strong> {comment['reason']}</small>
                        </div>
                        """, unsafe_allow_html=True)
    
    with tab3:
        st.markdown("## 💬 All Comments Browser with Advanced Filtering")
        
        if not st.session_state.ultimate_analysis_results:
            st.warning("⚠️ Please analyze a file first!")
        else:
            selected_file = st.selectbox(
                "📁 Select file:",
                list(st.session_state.ultimate_analysis_results.keys()),
                key="all_comments_ultimate"
            )
            
            if selected_file:
                results = st.session_state.ultimate_analysis_results[selected_file]
                individual_results = results.get('sentiment_analysis', {}).get('individual_results', [])
                
                # Create comprehensive dataframe
                comments_data = []
                for i, result in enumerate(individual_results, 1):
                    ensemble = result.get('ensemble', {})
                    comments_data.append({
                        'ID': i,
                        'Comment': result.get('text', ''),
                        'Sentiment': ensemble.get('sentiment', 'neutral').title(),
                        'Confidence': ensemble.get('confidence', 0),
                        'Length': len(result.get('text', '')),
                        'VADER': result.get('vader', {}).get('compound', 0),
                        'TextBlob': result.get('textblob', {}).get('polarity', 0)
                    })
                
                df = pd.DataFrame(comments_data)
                
                if not df.empty:
                    # Filters
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        sentiment_filter = st.selectbox(
                            "Filter by Sentiment:",
                            ["All", "Positive", "Negative", "Neutral"]
                        )
                    
                    with col2:
                        min_confidence = st.slider("Min Confidence:", 0.0, 1.0, 0.0)
                    
                    with col3:
                        min_length = st.number_input("Min Length:", 0, 1000, 0)
                    
                    with col4:
                        search_term = st.text_input("Search:", placeholder="Enter keywords...")
                    
                    # Apply filters
                    filtered_df = df.copy()
                    
                    if sentiment_filter != "All":
                        filtered_df = filtered_df[filtered_df['Sentiment'] == sentiment_filter]
                    
                    if min_confidence > 0:
                        filtered_df = filtered_df[filtered_df['Confidence'] >= min_confidence]
                    
                    if min_length > 0:
                        filtered_df = filtered_df[filtered_df['Length'] >= min_length]
                    
                    if search_term:
                        filtered_df = filtered_df[filtered_df['Comment'].str.contains(search_term, case=False, na=False)]
                    
                    st.info(f"Showing {len(filtered_df)} of {len(df)} comments")
                    
                    # Display with styling
                    for _, row in filtered_df.head(20).iterrows():
                        sentiment = row['Sentiment'].lower()
                        emoji = {"positive": "😊", "negative": "😠", "neutral": "😐"}.get(sentiment, "😐")
                        confidence = row['Confidence']
                        
                        if confidence > 0.8:
                            importance_class = "importance-high"
                            importance_text = "HIGH PRIORITY"
                        elif confidence > 0.6:
                            importance_class = "importance-medium"
                            importance_text = "MEDIUM PRIORITY"
                        else:
                            importance_class = "importance-low"
                            importance_text = "LOW PRIORITY"
                        
                        st.markdown(f"""
                        <div class="comment-{sentiment}">
                            <div style="display: flex; justify-content: space-between; margin-bottom: 10px;">
                                <h4>{emoji} {row['Sentiment']} (ID: {row['ID']})</h4>
                                <span class="{importance_class}">{importance_text}</span>
                            </div>
                            <p><strong>Comment:</strong> {row['Comment']}</p>
                            <div style="display: flex; justify-content: space-between; font-size: 0.8rem; color: #666;">
                                <span>Confidence: {confidence:.2f}</span>
                                <span>Length: {row['Length']} chars</span>
                                <span>VADER: {row['VADER']:.2f}</span>
                                <span>TextBlob: {row['TextBlob']:.2f}</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
    
    with tab4:
        st.markdown("## 📊 Advanced ML Analytics Lab")
        
        if not st.session_state.ultimate_analysis_results:
            st.warning("⚠️ Please analyze a file first!")
        else:
            selected_file = st.selectbox(
                "📁 Select file for ML analysis:",
                list(st.session_state.ultimate_analysis_results.keys()),
                key="ml_analysis_ultimate"
            )
            
            if selected_file:
                results = st.session_state.ultimate_analysis_results[selected_file]
                individual_results = results.get('sentiment_analysis', {}).get('individual_results', [])
                texts = [result.get('text', '') for result in individual_results if result.get('text', '').strip()]
                
                if len(texts) >= 10:
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        run_topics = st.checkbox("🔍 Topic Modeling", value=True)
                        n_topics = st.slider("Topics", 3, 10, 5)
                    
                    with col2:
                        run_clustering = st.checkbox("📊 Clustering", value=True)
                        cluster_method = st.selectbox("Method", ["auto", "kmeans", "dbscan"])
                    
                    with col3:
                        run_quality = st.checkbox("🎯 Quality Check", value=True)
                    
                    if st.button("🚀 Run ML Analysis", type="primary"):
                        with st.spinner("🤖 Running advanced ML analysis..."):
                            analyzer = AdvancedAnalyzer()
                            
                            if run_topics:
                                st.subheader("🔍 Topic Modeling")
                                topic_results = analyzer.perform_topic_modeling(texts, n_topics=n_topics)
                                
                                if 'topics' in topic_results:
                                    for i, topic in enumerate(topic_results['topics']):
                                        with st.expander(f"📝 Topic {i+1}: {', '.join(topic['dominant_words'][:3])}"):
                                            words_str = ", ".join([f"{word} ({weight:.3f})" for word, weight in topic['words'][:8]])
                                            st.write(f"**Key terms:** {words_str}")
                                else:
                                    st.error(f"Topic modeling failed: {topic_results.get('error')}")
                            
                            if run_clustering:
                                st.subheader("📊 Comment Clustering")
                                cluster_results = analyzer.perform_comment_clustering(texts, method=cluster_method)
                                
                                if 'clusters' in cluster_results:
                                    col1, col2 = st.columns(2)
                                    with col1:
                                        st.metric("Clusters Found", cluster_results['n_clusters'])
                                    with col2:
                                        silhouette = cluster_results.get('silhouette_score')
                                        if silhouette:
                                            st.metric("Quality Score", f"{silhouette:.3f}")
                                    
                                    for cluster_id, info in cluster_results['clusters'].items():
                                        with st.expander(f"📂 Cluster {cluster_id} ({info['size']} comments)"):
                                            st.write(f"**Terms:** {', '.join(info['representative_terms'][:8])}")
                                            st.write("**Samples:**")
                                            for sample in info['sample_comments'][:2]:
                                                st.write(f"• {sample[:150]}...")
                                else:
                                    st.error(f"Clustering failed: {cluster_results.get('error')}")
                            
                            if run_quality:
                                st.subheader("🎯 Quality Analysis")
                                quality_results = analyzer.detect_comment_quality_issues(texts)
                                
                                if 'quality_score' in quality_results:
                                    quality_score = quality_results['quality_score']
                                    st.metric("Overall Quality Score", f"{quality_score:.1f}/100")
                                    
                                    issues = quality_results.get('issues_found', {})
                                    if any(issues.values()):
                                        st.markdown("**Issues Detected:**")
                                        for issue, count in issues.items():
                                            if count > 0:
                                                st.write(f"• {issue.title()}: {count} comments")
                                    else:
                                        st.success("✅ No quality issues detected!")
                                else:
                                    st.error(f"Quality analysis failed: {quality_results.get('error')}")
                            
                            st.success("✅ ML Analysis completed!")
                else:
                    st.warning("⚠️ Need at least 10 comments for ML analysis")
    
    with tab5:
        st.markdown("## 🤖 AI Assistant Chat")
        
        # Display chat messages
        for message in st.session_state.ultimate_chat_messages[-8:]:
            with st.chat_message(message["role"]):
                st.write(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask about your analysis results..."):
            st.session_state.ultimate_chat_messages.append({"role": "user", "content": prompt})
            
            # Get AI response
            analysis_context = st.session_state.ultimate_analysis_results
            try:
                response = consultation_chatbot.get_response(prompt, analysis_results=analysis_context)
                ai_message = response.get("message", "Sorry, I couldn't process that.")
            except Exception as e:
                ai_message = f"I'm having trouble: {str(e)}"
            
            st.session_state.ultimate_chat_messages.append({"role": "assistant", "content": ai_message})
            st.rerun()
        
        # Quick actions
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("📊 Explain Results"):
                explanation = "I can explain your sentiment analysis, show key insights, and help interpret the results."
                st.session_state.ultimate_chat_messages.append({"role": "assistant", "content": explanation})
                st.rerun()
        
        with col2:
            if st.button("💡 Get Insights"):
                insights = "Based on your analysis, I can provide insights about stakeholder sentiment and recommendations."
                st.session_state.ultimate_chat_messages.append({"role": "assistant", "content": insights})
                st.rerun()
        
        with col3:
            if st.button("🔄 Clear Chat"):
                st.session_state.ultimate_chat_messages = [
                    {"role": "assistant", "content": "🤖 Chat cleared! How can I help?"}
                ]
                st.rerun()
    
    with tab6:
        st.markdown("## 📈 Live Monitoring Dashboard")
        
        # Live metrics simulation
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="ultimate-card" style="text-align: center;">
                <h3>📥 Comments Today</h3>
                <h2 style="color: #667eea;">{}</h2>
                <small>↑ 12% from yesterday</small>
            </div>
            """.format(np.random.randint(50, 200)), unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="ultimate-card" style="text-align: center;">
                <h3>😊 Positive Rate</h3>
                <h2 style="color: #28a745;">{:.1f}%</h2>
                <small>↑ 5.2% this hour</small>
            </div>
            """.format(np.random.uniform(40, 80)), unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="ultimate-card" style="text-align: center;">
                <h3>⚠️ Issues Flagged</h3>
                <h2 style="color: #dc3545;">{}</h2>
                <small>Need attention</small>
            </div>
            """.format(np.random.randint(0, 10)), unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
            <div class="ultimate-card" style="text-align: center;">
                <h3>👥 Active Users</h3>
                <h2 style="color: #17a2b8;">{}</h2>
                <small>Online now</small>
            </div>
            """.format(np.random.randint(5, 25)), unsafe_allow_html=True)
        
        # Live chart
        st.subheader("📊 Real-time Comment Volume")
        
        current_time = datetime.now()
        times = [current_time - timedelta(hours=i) for i in range(24, 0, -1)]
        values = [max(0, np.random.poisson(8) + np.sin(i/4) * 3) for i in range(24)]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=times, y=values,
            mode='lines+markers',
            line=dict(color='#667eea', width=3),
            marker=dict(size=6)
        ))
        fig.update_layout(
            title="Comment Volume Over Last 24 Hours",
            xaxis_title="Time", yaxis_title="Comments",
            height=400, showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)
        
        if st.button("🔄 Refresh Data"):
            st.rerun()
    
    with tab7:
        st.markdown("## 📄 Ultimate Reports & Export")
        
        if not st.session_state.ultimate_analysis_results:
            st.warning("⚠️ Please analyze a file first!")
        else:
            selected_file = st.selectbox(
                "📁 Select file for export:",
                list(st.session_state.ultimate_analysis_results.keys()),
                key="export_ultimate"
            )
            
            if selected_file:
                results = st.session_state.ultimate_analysis_results[selected_file]
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    if st.button("📄 JSON Export"):
                        json_data = json.dumps(results, indent=2, default=str)
                        st.download_button(
                            "💾 Download JSON",
                            data=json_data,
                            file_name=f"ultimate_analysis_{selected_file}.json",
                            mime="application/json"
                        )
                
                with col2:
                    if st.button("📊 CSV Summary"):
                        individual_results = results.get('sentiment_analysis', {}).get('individual_results', [])
                        
                        csv_data = []
                        for i, result in enumerate(individual_results, 1):
                            ensemble = result.get('ensemble', {})
                            csv_data.append({
                                'ID': i,
                                'Comment': result.get('text', ''),
                                'Sentiment': ensemble.get('sentiment', 'neutral'),
                                'Confidence': ensemble.get('confidence', 0),
                                'VADER': result.get('vader', {}).get('compound', 0),
                                'TextBlob': result.get('textblob', {}).get('polarity', 0)
                            })
                        
                        if csv_data:
                            csv_df = pd.DataFrame(csv_data)
                            csv_string = csv_df.to_csv(index=False)
                            st.download_button(
                                "💾 Download CSV",
                                data=csv_string,
                                file_name=f"ultimate_summary_{selected_file}.csv",
                                mime="text/csv"
                            )
                
                with col3:
                    if st.button("📋 Executive Report"):
                        # Generate executive report
                        sentiment_stats = results.get('sentiment_analysis', {}).get('overall_statistics', {})
                        sentiment_dist = sentiment_stats.get('sentiment_distribution', {}).get('ensemble', {})
                        total_comments = results.get('total_comments', 0)
                        
                        pos_pct = sentiment_dist.get('positive', {}).get('percentage', 0)
                        neg_pct = sentiment_dist.get('negative', {}).get('percentage', 0)
                        
                        report = f"""
# 🚀 ULTIMATE eConsultation Analysis Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**File:** {selected_file}
**Tool:** Ultimate eConsultation Analyzer

## 📈 Executive Summary

### Key Metrics
- **Total Comments:** {total_comments:,}
- **Positive Sentiment:** {pos_pct:.1f}%
- **Negative Sentiment:** {neg_pct:.1f}%

### Assessment
{'**📈 POSITIVE RECEPTION** - Strong public support detected.' if pos_pct > neg_pct else '**📉 CONCERNS RAISED** - Significant issues need attention.' if neg_pct > 40 else '**🔄 MIXED RECEPTION** - Balanced opinions.'}

### Recommendations
{'- Leverage strong positive sentiment for implementation' if pos_pct > 60 else ''}
{'- Address negative feedback immediately - ' + str(neg_pct) + '% concerns need review' if neg_pct > 30 else ''}
- Continue stakeholder engagement
- Monitor sentiment trends

---
*Generated by Ultimate eConsultation Analyzer*
                        """
                        
                        st.download_button(
                            "💾 Download Report",
                            data=report,
                            file_name=f"executive_report_{selected_file}.md",
                            mime="text/markdown"
                        )
                
                with col4:
                    if st.button("📦 Complete Package"):
                        # Create ZIP package
                        zip_buffer = io.BytesIO()
                        
                        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                            # Add JSON
                            json_data = json.dumps(results, indent=2, default=str)
                            zip_file.writestr(f"analysis_{selected_file}.json", json_data)
                            
                            # Add CSV
                            individual_results = results.get('sentiment_analysis', {}).get('individual_results', [])
                            csv_data = []
                            for i, result in enumerate(individual_results, 1):
                                ensemble = result.get('ensemble', {})
                                csv_data.append({
                                    'ID': i,
                                    'Comment': result.get('text', ''),
                                    'Sentiment': ensemble.get('sentiment', 'neutral'),
                                    'Confidence': ensemble.get('confidence', 0)
                                })
                            
                            if csv_data:
                                csv_df = pd.DataFrame(csv_data)
                                zip_file.writestr(f"summary_{selected_file}.csv", csv_df.to_csv(index=False))
                        
                        zip_buffer.seek(0)
                        
                        st.download_button(
                            "💾 Download Package",
                            data=zip_buffer.getvalue(),
                            file_name=f"ultimate_package_{selected_file}.zip",
                            mime="application/zip"
                        )

if __name__ == "__main__":
    main()
