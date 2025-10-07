"""
Streamlit Web Interface for eConsultation Analyzer
Provides an intuitive web-based interface for analyzing consultation feedback
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from pathlib import Path
import io
import sys
import logging
from datetime import datetime
import json
import zipfile

# Add the src directory to path to import our modules
sys.path.append(str(Path(__file__).parent))

# Check for dependencies and provide helpful error messages
try:
    from econsultation_analyzer import eConsultationAnalyzer, analyze_econsultation_file
    from data_processor import DataProcessor
    from sentiment_analyzer import SentimentAnalyzer
    from summarizer import TextSummarizer
    from wordcloud_generator import WordCloudGenerator
    from ai_assistant import consultation_chatbot
except ImportError as e:
    st.error(f"Failed to import required modules: {e}")
    st.error("Please ensure all dependencies are installed. Run: pip install -r requirements.txt")
    st.stop()

try:
    from advanced_analytics import AdvancedAnalyzer
    ADVANCED_ANALYTICS_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Advanced analytics not available: {e}")
    ADVANCED_ANALYTICS_AVAILABLE = False
    
    class AdvancedAnalyzer:
        """Dummy class when advanced analytics is not available"""
        def __init__(self):
            pass
        
        def perform_topic_modeling(self, *args, **kwargs):
            return {"error": "Advanced analytics dependencies not available"}
        
        def perform_comment_clustering(self, *args, **kwargs):
            return {"error": "Advanced analytics dependencies not available"}
        
        def detect_comment_quality_issues(self, *args, **kwargs):
            return {"error": "Advanced analytics dependencies not available"}

# Configure logging
logging.basicConfig(level=logging.INFO)

# Page configuration
st.set_page_config(
    page_title="eConsultation Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main > div {
    padding-top: 2rem;
}
.stAlert > div {
    padding-top: 1rem;
}
.metric-card {
    background-color: #f0f2f6;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 4px solid #1f77b4;
}
.insight-box {
    background-color: #e8f4f8;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 4px solid #17becf;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if 'analysis_results' not in st.session_state:
        st.session_state.analysis_results = None
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = None
    if 'processed_data' not in st.session_state:
        st.session_state.processed_data = None

def display_sentiment_distribution(sentiment_stats):
    """Display sentiment distribution charts"""
    if 'sentiment_distribution' not in sentiment_stats:
        return
    
    ensemble_dist = sentiment_stats['sentiment_distribution'].get('ensemble', {})
    if not ensemble_dist:
        return
    
    # Prepare data for visualization
    sentiments = list(ensemble_dist.keys())
    counts = [ensemble_dist[s]['count'] for s in sentiments]
    percentages = [ensemble_dist[s]['percentage'] for s in sentiments]
    
    # Create two columns for charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Pie chart
        fig_pie = px.pie(
            values=counts,
            names=sentiments,
            title="Sentiment Distribution",
            color_discrete_map={
                'positive': '#2ecc71',
                'negative': '#e74c3c',
                'neutral': '#95a5a6'
            }
        )
        fig_pie.update_traces(textinfo='percent+label')
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        # Bar chart
        fig_bar = px.bar(
            x=sentiments,
            y=counts,
            title="Sentiment Counts",
            color=sentiments,
            color_discrete_map={
                'positive': '#2ecc71',
                'negative': '#e74c3c',
                'neutral': '#95a5a6'
            }
        )
        fig_bar.update_layout(showlegend=False)
        fig_bar.update_xaxes(title="Sentiment")
        fig_bar.update_yaxes(title="Number of Comments")
        st.plotly_chart(fig_bar, use_container_width=True)

def display_word_statistics(word_stats):
    """Display word frequency statistics"""
    if not word_stats or 'most_common_words' not in word_stats:
        return
    
    # Top words chart
    top_words = word_stats['most_common_words'][:15]
    if top_words:
        words = [item[0] for item in top_words]
        frequencies = [item[1] for item in top_words]
        
        fig = px.bar(
            x=frequencies,
            y=words,
            orientation='h',
            title="Top 15 Keywords",
            labels={'x': 'Frequency', 'y': 'Keywords'}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

def display_category_analysis(category_analysis):
    """Display category-based analysis"""
    if not category_analysis:
        return
    
    st.subheader("Category Analysis")
    
    # Category metrics
    categories = list(category_analysis.keys())
    
    if len(categories) > 1:
        cols = st.columns(min(len(categories), 4))
        
        for i, (category, analysis) in enumerate(category_analysis.items()):
            with cols[i % 4]:
                comment_count = analysis.get('comment_count', 0)
                st.metric(
                    label=category.title(),
                    value=f"{comment_count} comments"
                )
        
        # Category sentiment distribution
        category_sentiments = {}
        for category, analysis in category_analysis.items():
            sentiment_dist = analysis.get('sentiment_statistics', {}).get('sentiment_distribution', {})
            ensemble_dist = sentiment_dist.get('ensemble', {})
            category_sentiments[category] = {
                'positive': ensemble_dist.get('positive', {}).get('percentage', 0),
                'negative': ensemble_dist.get('negative', {}).get('percentage', 0),
                'neutral': ensemble_dist.get('neutral', {}).get('percentage', 0)
            }
        
        if category_sentiments:
            # Create stacked bar chart
            categories = list(category_sentiments.keys())
            positive_vals = [category_sentiments[cat]['positive'] for cat in categories]
            negative_vals = [category_sentiments[cat]['negative'] for cat in categories]
            neutral_vals = [category_sentiments[cat]['neutral'] for cat in categories]
            
            fig = go.Figure()
            fig.add_trace(go.Bar(name='Positive', x=categories, y=positive_vals, marker_color='#2ecc71'))
            fig.add_trace(go.Bar(name='Negative', x=categories, y=negative_vals, marker_color='#e74c3c'))
            fig.add_trace(go.Bar(name='Neutral', x=categories, y=neutral_vals, marker_color='#95a5a6'))
            
            fig.update_layout(
                barmode='stack',
                title='Sentiment Distribution by Category (%)',
                xaxis_title='Category',
                yaxis_title='Percentage'
            )
            
            st.plotly_chart(fig, use_container_width=True)

def display_insights(insights):
    """Display insights and recommendations"""
    if not insights:
        return
    
    st.subheader("Key Insights & Recommendations")
    
    # Key findings
    if insights.get('key_findings'):
        st.markdown("**Key Findings:**")
        for finding in insights['key_findings']:
            st.markdown(f"• {finding}")
        st.markdown("")
    
    # Sentiment insights
    if insights.get('sentiment_insights'):
        st.markdown("**Sentiment Insights:**")
        for insight in insights['sentiment_insights']:
            st.markdown(f"• {insight}")
        st.markdown("")
    
    # Content insights
    if insights.get('content_insights'):
        st.markdown("**Content Insights:**")
        for insight in insights['content_insights']:
            st.markdown(f"• {insight}")
        st.markdown("")
    
    # Recommendations
    if insights.get('recommendations'):
        st.markdown("**Recommendations:**")
        for rec in insights['recommendations']:
            st.markdown(f"• {rec}")

def display_comments_with_filtering(results):
    """Display comments with sentiment filtering and search functionality"""
    if 'data_processing' not in results or 'processed_comments' not in results['data_processing']:
        st.warning("No comment data available for filtering.")
        return
    
    processed_comments = results['data_processing']['processed_comments']
    sentiment_results = results.get('sentiment_analysis', {}).get('individual_results', [])
    
    if not processed_comments:
        st.warning("No processed comments found.")
        return
    
    # Create a comprehensive dataframe
    df_data = []
    for i, comment_data in enumerate(processed_comments):
        row = {
            'id': i,
            'comment': comment_data.get('comment', ''),
            'category': comment_data.get('category', 'General'),
            'stakeholder': comment_data.get('stakeholder', 'Anonymous'),
            'length': len(comment_data.get('comment', '')),
        }
        
        # Add sentiment if available
        if i < len(sentiment_results) and sentiment_results[i].get('ensemble'):
            sentiment_data = sentiment_results[i]['ensemble']
            row['sentiment'] = sentiment_data.get('sentiment', 'neutral')
            row['confidence'] = sentiment_data.get('confidence', 0.5)
        else:
            row['sentiment'] = 'neutral'
            row['confidence'] = 0.5
        
        df_data.append(row)
    
    df = pd.DataFrame(df_data)
    
    if df.empty:
        st.warning("No comment data to display.")
        return
    
    st.subheader("💬 Comment Analysis & Filtering")
    
    # Filtering controls
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        sentiment_filter = st.selectbox(
            "Filter by Sentiment",
            options=['All', 'positive', 'negative', 'neutral'],
            index=0
        )
    
    with col2:
        category_options = ['All'] + list(df['category'].unique())
        category_filter = st.selectbox(
            "Filter by Category",
            options=category_options,
            index=0
        )
    
    with col3:
        min_length = st.number_input(
            "Min Comment Length",
            min_value=0,
            max_value=int(df['length'].max()) if not df.empty else 1000,
            value=0
        )
    
    with col4:
        search_term = st.text_input(
            "Search Comments",
            placeholder="Enter keywords..."
        )
    
    # Apply filters
    filtered_df = df.copy()
    
    if sentiment_filter != 'All':
        filtered_df = filtered_df[filtered_df['sentiment'] == sentiment_filter]
    
    if category_filter != 'All':
        filtered_df = filtered_df[filtered_df['category'] == category_filter]
    
    if min_length > 0:
        filtered_df = filtered_df[filtered_df['length'] >= min_length]
    
    if search_term:
        filtered_df = filtered_df[filtered_df['comment'].str.contains(search_term, case=False, na=False)]
    
    # Display filter results
    st.info(f"Showing {len(filtered_df)} of {len(df)} comments")
    
    if len(filtered_df) == 0:
        st.warning("No comments match the selected filters.")
        return
    
    # Sentiment distribution of filtered results
    if len(filtered_df) > 0:
        sentiment_counts = filtered_df['sentiment'].value_counts()
        col1, col2 = st.columns(2)
        
        with col1:
            fig_pie = px.pie(
                values=sentiment_counts.values,
                names=sentiment_counts.index,
                title="Filtered Comments Sentiment Distribution",
                color_discrete_map={
                    'positive': '#2ecc71',
                    'negative': '#e74c3c',
                    'neutral': '#95a5a6'
                }
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            category_counts = filtered_df['category'].value_counts()
            fig_bar = px.bar(
                x=category_counts.index,
                y=category_counts.values,
                title="Comments by Category",
                labels={'x': 'Category', 'y': 'Count'}
            )
            fig_bar.update_xaxes(tickangle=45)
            st.plotly_chart(fig_bar, use_container_width=True)
    
    # Display comments
    st.subheader("📝 Individual Comments")
    
    # Pagination
    page_size = 10
    total_pages = (len(filtered_df) - 1) // page_size + 1
    
    if total_pages > 1:
        page = st.selectbox("Page", range(1, total_pages + 1)) - 1
    else:
        page = 0
    
    start_idx = page * page_size
    end_idx = start_idx + page_size
    page_df = filtered_df.iloc[start_idx:end_idx]
    
    # Display comments with styling
    for _, row in page_df.iterrows():
        sentiment_color = {
            'positive': '#d4edda',
            'negative': '#f8d7da',
            'neutral': '#e2e3e5'
        }.get(row['sentiment'], '#e2e3e5')
        
        sentiment_emoji = {
            'positive': '😊',
            'negative': '😞',
            'neutral': '😐'
        }.get(row['sentiment'], '😐')
        
        st.markdown(f"""
        <div style="background-color: {sentiment_color}; padding: 10px; border-radius: 5px; margin: 10px 0;">
            <div style="display: flex; justify-content: between; margin-bottom: 5px;">
                <span><strong>{sentiment_emoji} {row['sentiment'].title()}</strong> (Confidence: {row['confidence']:.2f})</span>
                <span style="margin-left: auto;"><strong>Category:</strong> {row['category']} | <strong>Stakeholder:</strong> {row['stakeholder']}</span>
            </div>
            <p style="margin: 5px 0; white-space: pre-wrap;">{row['comment']}</p>
            <small style="color: #666;">Length: {row['length']} characters | ID: {row['id']}</small>
        </div>
        """, unsafe_allow_html=True)

def display_advanced_analytics(results):
    """Display advanced analytics including topic modeling and clustering"""
    st.header("🧪 Advanced Analytics")
    
    if not ADVANCED_ANALYTICS_AVAILABLE:
        st.warning("🚧 Advanced analytics features require additional dependencies.")
        st.info("To enable advanced analytics, install the required packages:\n```bash\npip install scikit-learn networkx umap-learn\n```")
        return
    
    if 'data_processing' not in results or 'processed_comments' not in results['data_processing']:
        st.warning("No processed comment data available for advanced analytics.")
        return
    
    processed_comments = results['data_processing']['processed_comments']
    texts = [comment.get('comment', '') for comment in processed_comments if comment.get('comment', '').strip()]
    
    if len(texts) < 10:
        st.warning("Need at least 10 comments for meaningful advanced analytics.")
        return
    
    # Initialize advanced analyzer
    analyzer = AdvancedAnalyzer()
    
    # Add controls for analytics
    st.subheader("🎡 Analytics Controls")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        run_topic_modeling = st.checkbox("Run Topic Modeling", value=True)
        n_topics = st.slider("Number of Topics", min_value=3, max_value=10, value=5)
    
    with col2:
        run_clustering = st.checkbox("Run Comment Clustering", value=True)
        clustering_method = st.selectbox("Clustering Method", ['auto', 'kmeans', 'dbscan'])
    
    with col3:
        run_quality_check = st.checkbox("Run Quality Analysis", value=True)
    
    if st.button("🚀 Run Advanced Analytics", type="primary"):
        with st.spinner("Running advanced analytics... This may take a few minutes."):
            analytics_results = {}
            
            # Topic Modeling
            if run_topic_modeling:
                st.info("Running topic modeling...")
                topic_results = analyzer.perform_topic_modeling(texts, n_topics=n_topics)
                analytics_results['topic_modeling'] = topic_results
                
                if 'error' not in topic_results:
                    st.subheader("📝 Topic Analysis")
                    
                    # Display topics
                    for topic in topic_results.get('topics', []):
                        topic_words = [word for word, _ in topic['words'][:5]]
                        st.markdown(f"**Topic {topic['id'] + 1}:** {', '.join(topic_words)}")
                    
                    # Topic distribution visualization
                    if topic_results.get('document_topics'):
                        topic_counts = pd.Series(topic_results['document_topics']).value_counts().sort_index()
                        fig_topics = px.bar(
                            x=[f"Topic {i+1}" for i in topic_counts.index],
                            y=topic_counts.values,
                            title="Document Distribution Across Topics",
                            labels={'x': 'Topic', 'y': 'Number of Documents'}
                        )
                        st.plotly_chart(fig_topics, use_container_width=True)
                else:
                    st.error(f"Topic modeling failed: {topic_results.get('error', 'Unknown error')}")
            
            # Clustering
            if run_clustering:
                st.info("Running comment clustering...")
                cluster_results = analyzer.perform_comment_clustering(texts, method=clustering_method)
                analytics_results['clustering'] = cluster_results
                
                if 'error' not in cluster_results:
                    st.subheader("🔍 Clustering Analysis")
                    
                    n_clusters = cluster_results.get('n_clusters', 0)
                    silhouette = cluster_results.get('silhouette_score')
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Clusters Found", n_clusters)
                    with col2:
                        if silhouette:
                            st.metric("Silhouette Score", f"{silhouette:.3f}")
                    with col3:
                        noise_points = cluster_results.get('noise_points', 0)
                        st.metric("Noise Points", noise_points)
                    
                    # Display cluster information
                    clusters = cluster_results.get('clusters', {})
                    for cluster_id, cluster_info in clusters.items():
                        with st.expander(f"Cluster {cluster_id} ({cluster_info['size']} comments, {cluster_info['percentage']:.1f}%)"):
                            st.markdown("**Representative Terms:**")
                            st.markdown(", ".join(cluster_info['representative_terms'][:10]))
                            
                            st.markdown("**Sample Comments:**")
                            for i, comment in enumerate(cluster_info['sample_comments'][:3], 1):
                                st.markdown(f"{i}. {comment[:200]}{'...' if len(comment) > 200 else ''}")
                else:
                    st.error(f"Clustering failed: {cluster_results.get('error', 'Unknown error')}")
            
            # Quality Analysis
            if run_quality_check:
                st.info("Running quality analysis...")
                quality_results = analyzer.detect_comment_quality_issues(texts)
                analytics_results['quality_analysis'] = quality_results
                
                if 'error' not in quality_results:
                    st.subheader("🎯 Quality Analysis")
                    
                    quality_score = quality_results.get('quality_score', 0)
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Overall Quality Score", f"{quality_score:.1f}/100")
                    
                    issues_found = quality_results.get('issues_found', {})
                    if any(issues_found.values()):
                        st.markdown("**Issues Detected:**")
                        for issue_type, count in issues_found.items():
                            if count > 0:
                                st.markdown(f"• {issue_type.replace('_', ' ').title()}: {count} comments")
                    else:
                        st.success("No significant quality issues detected!")
                else:
                    st.error(f"Quality analysis failed: {quality_results.get('error', 'Unknown error')}")
            
            # Store results in session state
            if analytics_results:
                if 'advanced_analytics' not in st.session_state:
                    st.session_state.advanced_analytics = {}
                st.session_state.advanced_analytics.update(analytics_results)
                st.success("✅ Advanced analytics completed successfully!")

def create_download_package(results, output_dir):
    """Create a ZIP file with all analysis outputs"""
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Add JSON results
        json_data = json.dumps(results, indent=2, default=str)
        zip_file.writestr("analysis_results.json", json_data)
        
        # Add visualization files if they exist
        if 'visualizations' in results and 'wordcloud_files' in results['visualizations']:
            wordcloud_files = results['visualizations']['wordcloud_files']
            for viz_type, file_path in wordcloud_files.items():
                if Path(file_path).exists():
                    zip_file.write(file_path, f"visualizations/{Path(file_path).name}")
        
        # Add summary report
        if 'report_summary' in results:
            zip_file.writestr("summary_report.txt", results['report_summary'])
    
    zip_buffer.seek(0)
    return zip_buffer.getvalue()

def main():
    """Main Streamlit application"""
    initialize_session_state()
    
    # Header
    st.title("🏛️ eConsultation Analyzer")
    st.markdown("""
    Analyze stakeholder feedback from eConsultation processes with AI-powered 
    **Sentiment Analysis**, **Text Summarization**, and **Word Cloud Generation**.
    """)
    
    # Sidebar
    st.sidebar.title("Analysis Configuration")
    
    # File upload
    uploaded_file = st.sidebar.file_uploader(
        "Upload consultation data",
        type=['csv', 'json', 'xlsx', 'txt'],
        help="Upload a file containing stakeholder comments/feedback"
    )
    
    # Analysis options
    st.sidebar.subheader("Analysis Options")
    
    use_transformer = st.sidebar.checkbox(
        "Use AI Models",
        value=True,
        help="Enable advanced transformer models for better analysis (slower but more accurate)"
    )
    
    auto_categorize = st.sidebar.checkbox(
        "Auto-categorize comments",
        value=True,
        help="Automatically categorize comments by topic"
    )
    
    generate_wordclouds = st.sidebar.checkbox(
        "Generate visualizations",
        value=True,
        help="Create word clouds and charts"
    )
    
    summary_length = st.sidebar.selectbox(
        "Summary length",
        options=['short', 'medium', 'long'],
        index=1,
        help="Target length for generated summaries"
    )
    
    # Analysis button
    if uploaded_file is not None:
        if st.sidebar.button("🚀 Start Analysis", type="primary"):
            with st.spinner("Analyzing consultation data... This may take a few minutes."):
                try:
                    # Save uploaded file temporarily
                    temp_dir = Path("temp")
                    temp_dir.mkdir(exist_ok=True)
                    
                    temp_file_path = temp_dir / uploaded_file.name
                    with open(temp_file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Initialize analyzer
                    output_dir = Path("output")
                    analyzer = eConsultationAnalyzer(
                        output_dir=output_dir,
                        use_transformer=use_transformer
                    )
                    st.session_state.analyzer = analyzer
                    
                    # Perform analysis
                    results = analyzer.analyze_from_file(
                        temp_file_path,
                        auto_categorize=auto_categorize,
                        generate_wordclouds=generate_wordclouds,
                        summary_length=summary_length
                    )
                    
                    # Generate report summary
                    report_summary = analyzer.generate_report_summary(results)
                    results['report_summary'] = report_summary
                    
                    # Export results
                    exported_files = analyzer.export_results(
                        results,
                        formats=['json', 'csv', 'excel']
                    )
                    results['exported_files'] = exported_files
                    
                    st.session_state.analysis_results = results
                    
                    # Clean up temp file
                    temp_file_path.unlink(missing_ok=True)
                    
                    st.success("✅ Analysis completed successfully!")
                    
                except Exception as e:
                    st.error(f"❌ Analysis failed: {str(e)}")
                    st.exception(e)
    
    # Display results
    if st.session_state.analysis_results is not None:
        results = st.session_state.analysis_results
        
        # Overview metrics
        st.header("📊 Analysis Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Total Comments",
                results.get('total_comments', 0)
            )
        
        with col2:
            if 'sentiment_analysis' in results:
                stats = results['sentiment_analysis']['overall_statistics']
                avg_length = stats.get('average_length', 0)
                st.metric(
                    "Avg. Comment Length",
                    f"{avg_length:.0f} chars"
                )
        
        with col3:
            if 'data_processing' in results:
                processing = results['data_processing']['metadata']
                categories = len(processing.get('category_distribution', {}))
                st.metric(
                    "Categories Found",
                    categories
                )
        
        with col4:
            timestamp = results.get('analysis_timestamp', '')
            if timestamp:
                date_str = timestamp.split('T')[0]
                st.metric(
                    "Analysis Date",
                    date_str
                )
        
        # Sentiment Analysis
        st.header("😊 Sentiment Analysis")
        
        if 'sentiment_analysis' in results:
            sentiment_stats = results['sentiment_analysis']['overall_statistics']
            display_sentiment_distribution(sentiment_stats)
            
            # Sentiment method comparison
            with st.expander("Method Comparison"):
                st.markdown("""
                **Analysis Methods Used:**
                - **VADER**: Lexicon-based sentiment analysis optimized for social media text
                - **TextBlob**: Rule-based sentiment analysis with polarity scores
                - **Transformer**: Deep learning model for contextual sentiment understanding
                - **Ensemble**: Combined result from all methods for highest accuracy
                """)
        
        # Text Summarization
        st.header("📝 Text Summarization")
        
        if 'summarization' in results:
            overall_summary = results['summarization']['overall_summary']
            
            if overall_summary.get('overall_summary'):
                st.subheader("Executive Summary")
                st.markdown(f"*{overall_summary['overall_summary']}*")
            
            # Key themes
            if overall_summary.get('key_themes'):
                st.subheader("Key Themes")
                themes_df = pd.DataFrame(overall_summary['key_themes'])
                
                if not themes_df.empty:
                    # Display as metrics
                    cols = st.columns(min(5, len(themes_df)))
                    for i, (_, row) in enumerate(themes_df.head(5).iterrows()):
                        with cols[i]:
                            st.metric(
                                label=row['theme'].title(),
                                value=row['frequency']
                            )
            
            # Common concerns
            if overall_summary.get('most_common_concerns'):
                with st.expander("Most Common Concerns"):
                    for i, concern in enumerate(overall_summary['most_common_concerns'][:5], 1):
                        st.markdown(f"{i}. {concern}")
        
        # Visualizations
        if 'visualizations' in results:
            st.header("☁️ Word Cloud Analysis")
            
            word_stats = results['visualizations'].get('word_statistics', {})
            display_word_statistics(word_stats)
            
            # Display word cloud images if available
            wordcloud_files = results['visualizations'].get('wordcloud_files', {})
            if wordcloud_files:
                st.subheader("Generated Visualizations")
                
                # Create columns for word cloud images
                available_files = [(k, v) for k, v in wordcloud_files.items() if Path(v).exists()]
                
                if available_files:
                    cols = st.columns(min(3, len(available_files)))
                    for i, (viz_type, file_path) in enumerate(available_files):
                        with cols[i % 3]:
                            try:
                                st.image(file_path, caption=viz_type.replace('_', ' ').title())
                            except Exception as e:
                                st.error(f"Could not display {viz_type}: {str(e)}")
        
        # Category Analysis
        if 'category_analysis' in results:
            display_category_analysis(results['category_analysis'])
        
        # Insights and Recommendations
        if 'insights_and_recommendations' in results:
            st.header("💡 Insights & Recommendations")
            display_insights(results['insights_and_recommendations'])
        
        # Comments with Filtering
        st.header("📋 Comments Analysis")
        display_comments_with_filtering(results)
        
        # Advanced Analytics
        display_advanced_analytics(results)
        
        # Export options
        st.header("💾 Export Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📄 Download JSON"):
                json_data = json.dumps(results, indent=2, default=str)
                st.download_button(
                    label="Download JSON Results",
                    data=json_data,
                    file_name="econsultation_analysis.json",
                    mime="application/json"
                )
        
        with col2:
            if 'exported_files' in results and 'csv' in results['exported_files']:
                csv_path = results['exported_files']['csv']
                if Path(csv_path).exists():
                    with open(csv_path, 'r', encoding='utf-8') as f:
                        csv_data = f.read()
                    st.download_button(
                        label="Download CSV Summary",
                        data=csv_data,
                        file_name="econsultation_summary.csv",
                        mime="text/csv"
                    )
        
        with col3:
            if st.button("📦 Download All"):
                try:
                    zip_data = create_download_package(results, Path("output"))
                    st.download_button(
                        label="Download Complete Package",
                        data=zip_data,
                        file_name="econsultation_analysis_complete.zip",
                        mime="application/zip"
                    )
                except Exception as e:
                    st.error(f"Failed to create download package: {str(e)}")
        
        # Report summary
        if 'report_summary' in results:
            with st.expander("📋 View Text Report"):
                st.text(results['report_summary'])
    
    # Help section
    with st.sidebar:
        st.markdown("---")
        st.subheader("ℹ️ Help")
        
        with st.expander("Supported File Formats"):
            st.markdown("""
            - **CSV**: Comma-separated values
            - **JSON**: JavaScript Object Notation
            - **Excel**: .xlsx, .xls files
            - **TXT**: Plain text (one comment per line)
            """)
        
        with st.expander("Data Requirements"):
            st.markdown("""
            Your data should contain:
            - A column with comment/feedback text
            - Optional: timestamps, categories, stakeholder info
            
            The system will automatically detect and map common column names.
            """)
        
        with st.expander("Analysis Features"):
            st.markdown("""
            - **Sentiment Analysis**: Positive/Negative/Neutral classification
            - **Text Summarization**: Key points extraction
            - **Word Clouds**: Visual keyword representation
            - **Categorization**: Automatic topic grouping
            - **Insights**: AI-generated recommendations
            """)
        
        # AI Chat Assistant
        st.markdown("---")
        st.subheader("🤖 AI Assistant")
        
        # Chat interface
        if "chat_messages" not in st.session_state:
            st.session_state.chat_messages = [
                {"role": "assistant", "content": "Hello! I'm your eConsultation Assistant. I can help you with submitting feedback, understanding analysis results, or answering questions about the consultation process. How can I help you today?"}
            ]
        
        # Display chat messages
        chat_container = st.container()
        with chat_container:
            for message in st.session_state.chat_messages[-3:]:  # Show last 3 messages
                with st.chat_message(message["role"]):
                    st.write(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask me anything about the consultation process..."):
            # Add user message to chat history
            st.session_state.chat_messages.append({"role": "user", "content": prompt})
            
            # Get AI response with analysis results if available
            analysis_context = st.session_state.analysis_results if hasattr(st.session_state, 'analysis_results') else None
            response = consultation_chatbot.get_response(prompt, analysis_results=analysis_context)
            
            # Add assistant response to chat history
            st.session_state.chat_messages.append({"role": "assistant", "content": response["message"]})
            
            # Rerun to update chat display
            st.rerun()

if __name__ == "__main__":
    main()