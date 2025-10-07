"""
Live Dashboard for eConsultation Analyzer
Real-time monitoring and admin features for consultation management
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import time
from typing import Dict, List, Any
from pathlib import Path

# Add refresh capability
if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = datetime.now()

def create_live_dashboard():
    """Create the live dashboard interface"""
    
    st.set_page_config(
        page_title="eConsultation Live Dashboard",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for better styling
    st.markdown("""
    <style>
    .metric-container {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 1rem;
        text-align: center;
    }
    .alert-box {
        background-color: #ff6b6b;
        color: white;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #51cf66;
        color: white;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.title("🏛️ eConsultation Live Dashboard")
    st.markdown("**Real-time Monitoring & Analytics**")
    
    # Auto-refresh controls
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        auto_refresh = st.checkbox("🔄 Auto-refresh (30 seconds)", value=True)
    with col2:
        if st.button("🔄 Refresh Now"):
            st.session_state.last_refresh = datetime.now()
            st.rerun()
    with col3:
        st.write(f"Last updated: {st.session_state.last_refresh.strftime('%H:%M:%S')}")
    
    # Auto-refresh logic
    if auto_refresh:
        time.sleep(1)  # Small delay to prevent too frequent updates
        if (datetime.now() - st.session_state.last_refresh).seconds > 30:
            st.session_state.last_refresh = datetime.now()
            st.rerun()
    
    # Sidebar controls
    with st.sidebar:
        st.header("🎛️ Dashboard Controls")
        
        # Time range selector
        time_range = st.selectbox(
            "📅 Time Range",
            ["Last Hour", "Last 24 Hours", "Last 7 Days", "Last 30 Days", "All Time"]
        )
        
        # Filter options
        st.subheader("🔍 Filters")
        show_categories = st.multiselect(
            "Categories",
            ["Compliance", "Financial", "Legal", "Technical", "Timeline", "General"],
            default=["Compliance", "Financial", "Legal"]
        )
        
        sentiment_filter = st.multiselect(
            "Sentiment",
            ["Positive", "Negative", "Neutral"],
            default=["Positive", "Negative", "Neutral"]
        )
        
        # Admin controls (if admin)
        if st.button("🔧 Admin Panel"):
            show_admin_panel()
    
    # Generate demo data (replace with real data in production)
    demo_data = generate_demo_data(time_range)
    
    # Main dashboard
    display_dashboard_metrics(demo_data)
    
    # Tabs for different views
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview", 
        "💬 Live Comments", 
        "📈 Trends", 
        "🤖 AI Insights",
        "⚠️ Alerts"
    ])
    
    with tab1:
        display_overview_tab(demo_data)
    
    with tab2:
        display_live_comments_tab(demo_data)
    
    with tab3:
        display_trends_tab(demo_data)
    
    with tab4:
        display_ai_insights_tab(demo_data)
    
    with tab5:
        display_alerts_tab(demo_data)

def generate_demo_data(time_range: str) -> Dict[str, Any]:
    """Generate realistic demo data for the dashboard"""
    
    # Time range mapping
    hours_map = {
        "Last Hour": 1,
        "Last 24 Hours": 24,
        "Last 7 Days": 168,
        "Last 30 Days": 720,
        "All Time": 8760
    }
    
    hours = hours_map.get(time_range, 24)
    now = datetime.now()
    
    # Generate time series data
    timestamps = []
    for i in range(hours):
        timestamps.append(now - timedelta(hours=hours-i))
    
    # Simulate realistic consultation data
    np.random.seed(42)  # For consistent demo data
    
    # Comments over time (with daily patterns)
    base_comments = []
    for ts in timestamps:
        hour = ts.hour
        # Simulate business hours pattern
        if 9 <= hour <= 17:
            base_rate = np.random.poisson(8)  # Higher during business hours
        else:
            base_rate = np.random.poisson(2)  # Lower off-hours
        base_comments.append(max(0, base_rate))
    
    # Sentiment distribution
    sentiment_dist = {
        'Positive': np.random.randint(200, 400),
        'Negative': np.random.randint(150, 300),
        'Neutral': np.random.randint(100, 250)
    }
    
    # Category distribution
    category_dist = {
        'Compliance': np.random.randint(80, 150),
        'Financial': np.random.randint(60, 120),
        'Legal': np.random.randint(40, 100),
        'Technical': np.random.randint(30, 80),
        'Timeline': np.random.randint(20, 60),
        'General': np.random.randint(50, 100)
    }
    
    # Recent comments
    sample_comments = [
        {"text": "The proposed changes will significantly impact small businesses...", "sentiment": "Negative", "category": "Financial", "time": "2 min ago"},
        {"text": "I appreciate the comprehensive approach to data protection...", "sentiment": "Positive", "category": "Legal", "time": "5 min ago"},
        {"text": "The implementation timeline seems reasonable but needs clarity...", "sentiment": "Neutral", "category": "Timeline", "time": "8 min ago"},
        {"text": "Excellent initiative for digital transformation!", "sentiment": "Positive", "category": "Technical", "time": "12 min ago"},
        {"text": "Concerns about compliance costs for SMEs...", "sentiment": "Negative", "category": "Compliance", "time": "15 min ago"},
    ]
    
    # AI Insights
    ai_insights = [
        {"type": "trend", "message": "📈 Negative sentiment increased 15% in last hour", "priority": "high"},
        {"type": "keyword", "message": "🔤 'Implementation cost' mentioned 23 times today", "priority": "medium"},
        {"type": "anomaly", "message": "⚠️ Unusual spike in comments at 2:30 PM", "priority": "low"},
        {"type": "stakeholder", "message": "👥 Tech companies show higher engagement", "priority": "medium"}
    ]
    
    return {
        'timestamps': timestamps,
        'comments_over_time': base_comments,
        'total_comments': sum(base_comments),
        'sentiment_distribution': sentiment_dist,
        'category_distribution': category_dist,
        'recent_comments': sample_comments,
        'ai_insights': ai_insights,
        'active_users': np.random.randint(50, 200),
        'processing_queue': np.random.randint(0, 10)
    }

def display_dashboard_metrics(data: Dict[str, Any]):
    """Display key metrics at the top"""
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.markdown("""
        <div class="metric-container">
            <h2>📝</h2>
            <h3>{:,}</h3>
            <p>Total Comments</p>
        </div>
        """.format(data['total_comments']), unsafe_allow_html=True)
    
    with col2:
        positive_pct = data['sentiment_distribution']['Positive'] / sum(data['sentiment_distribution'].values()) * 100
        st.markdown("""
        <div class="metric-container">
            <h2>😊</h2>
            <h3>{:.1f}%</h3>
            <p>Positive Sentiment</p>
        </div>
        """.format(positive_pct), unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-container">
            <h2>👥</h2>
            <h3>{:,}</h3>
            <p>Active Users</p>
        </div>
        """.format(data['active_users']), unsafe_allow_html=True)
    
    with col4:
        categories_active = len([k for k, v in data['category_distribution'].items() if v > 0])
        st.markdown("""
        <div class="metric-container">
            <h2>📂</h2>
            <h3>{}</h3>
            <p>Active Categories</p>
        </div>
        """.format(categories_active), unsafe_allow_html=True)
    
    with col5:
        status = "🟢 Healthy" if data['processing_queue'] < 5 else "🟡 Busy"
        st.markdown("""
        <div class="metric-container">
            <h2>⚙️</h2>
            <h3>{}</h3>
            <p>System Status</p>
        </div>
        """.format(status), unsafe_allow_html=True)

def display_overview_tab(data: Dict[str, Any]):
    """Display overview charts and statistics"""
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Sentiment pie chart
        fig_sentiment = px.pie(
            values=list(data['sentiment_distribution'].values()),
            names=list(data['sentiment_distribution'].keys()),
            title="📊 Sentiment Distribution",
            color_discrete_map={
                'Positive': '#2ecc71',
                'Negative': '#e74c3c',
                'Neutral': '#95a5a6'
            }
        )
        fig_sentiment.update_traces(textinfo='percent+label')
        st.plotly_chart(fig_sentiment, use_container_width=True)
    
    with col2:
        # Category bar chart
        fig_category = px.bar(
            x=list(data['category_distribution'].keys()),
            y=list(data['category_distribution'].values()),
            title="📂 Comments by Category",
            color=list(data['category_distribution'].values()),
            color_continuous_scale="viridis"
        )
        fig_category.update_layout(showlegend=False)
        st.plotly_chart(fig_category, use_container_width=True)
    
    # Comments over time
    fig_timeline = px.line(
        x=data['timestamps'][-24:],  # Last 24 hours
        y=data['comments_over_time'][-24:],
        title="📈 Comments Over Time (Last 24 Hours)",
        markers=True
    )
    fig_timeline.update_traces(line_color='#667eea')
    st.plotly_chart(fig_timeline, use_container_width=True)

def display_live_comments_tab(data: Dict[str, Any]):
    """Display live comments feed"""
    
    st.subheader("💬 Live Comments Feed")
    
    # Filter controls
    col1, col2, col3 = st.columns(3)
    with col1:
        sentiment_filter = st.selectbox("Filter by Sentiment", ["All", "Positive", "Negative", "Neutral"])
    with col2:
        category_filter = st.selectbox("Filter by Category", ["All"] + list(data['category_distribution'].keys()))
    with col3:
        auto_scroll = st.checkbox("Auto-scroll", value=True)
    
    # Comments feed
    for comment in data['recent_comments']:
        # Apply filters
        if sentiment_filter != "All" and comment['sentiment'] != sentiment_filter:
            continue
        if category_filter != "All" and comment['category'] != category_filter:
            continue
        
        # Sentiment styling
        sentiment_color = {
            'Positive': '#d4edda',
            'Negative': '#f8d7da', 
            'Neutral': '#e2e3e5'
        }
        
        st.markdown(f"""
        <div style="background-color: {sentiment_color[comment['sentiment']]}; padding: 1rem; border-radius: 5px; margin: 0.5rem 0;">
            <div style="display: flex; justify-content: between; align-items: center;">
                <span style="font-weight: bold; color: #495057;">
                    {comment['sentiment']} | {comment['category']} | {comment['time']}
                </span>
            </div>
            <p style="margin: 0.5rem 0 0 0; color: #212529;">{comment['text']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    if auto_scroll:
        st.markdown('<script>window.scrollTo(0,document.body.scrollHeight);</script>', unsafe_allow_html=True)

def display_trends_tab(data: Dict[str, Any]):
    """Display trend analysis and predictions"""
    
    st.subheader("📈 Trend Analysis")
    
    # Simulate hourly trends
    hours = list(range(24))
    hourly_comments = [max(0, np.random.poisson(5) + np.sin(h/24 * 2 * np.pi) * 3) for h in hours]
    hourly_sentiment = [0.6 + 0.3 * np.sin(h/24 * 2 * np.pi) for h in hours]
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Comments Volume by Hour', 'Average Sentiment by Hour'),
        vertical_spacing=0.1
    )
    
    # Comments volume
    fig.add_trace(
        go.Scatter(x=hours, y=hourly_comments, mode='lines+markers', 
                  name='Comments', line=dict(color='#667eea')),
        row=1, col=1
    )
    
    # Sentiment trend
    fig.add_trace(
        go.Scatter(x=hours, y=hourly_sentiment, mode='lines+markers',
                  name='Avg Sentiment', line=dict(color='#51cf66')),
        row=2, col=1
    )
    
    fig.update_layout(height=600, showlegend=True)
    fig.update_xaxes(title_text="Hour of Day", row=2, col=1)
    fig.update_yaxes(title_text="Comments Count", row=1, col=1)
    fig.update_yaxes(title_text="Sentiment Score", row=2, col=1)
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Predictions
    st.subheader("🔮 Predictions")
    
    col1, col2 = st.columns(2)
    with col1:
        st.success("📈 **Next Hour Prediction**: Expected 12-18 new comments")
        st.info("🎯 **Peak Activity**: Tomorrow 2-4 PM (based on patterns)")
    
    with col2:
        st.warning("⚠️ **Sentiment Alert**: Negative trend detected in 'Financial' category")
        st.success("✅ **System Load**: Normal processing capacity")

def display_ai_insights_tab(data: Dict[str, Any]):
    """Display AI-generated insights and recommendations"""
    
    st.subheader("🤖 AI-Powered Insights")
    
    # Priority-based styling
    priority_styles = {
        'high': {'bg': '#ff6b6b', 'icon': '🔴'},
        'medium': {'bg': '#ffd93d', 'icon': '🟡'},
        'low': {'bg': '#6bcf7f', 'icon': '🟢'}
    }
    
    for insight in data['ai_insights']:
        style = priority_styles[insight['priority']]
        
        st.markdown(f"""
        <div style="background-color: {style['bg']}; color: white; padding: 1rem; border-radius: 5px; margin: 0.5rem 0;">
            <h4>{style['icon']} {insight['type'].title()} Insight</h4>
            <p>{insight['message']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Word cloud simulation (text-based for demo)
    st.subheader("☁️ Trending Keywords")
    trending_words = [
        ("implementation", 45), ("cost", 38), ("timeline", 32), ("compliance", 28),
        ("impact", 25), ("business", 22), ("regulation", 20), ("digital", 18),
        ("transformation", 16), ("stakeholder", 14)
    ]
    
    # Create a simple text representation
    word_html = ""
    for word, freq in trending_words:
        size = min(freq, 30)  # Cap at 30px
        word_html += f'<span style="font-size: {size}px; margin: 5px; color: #{np.random.randint(0, 16777215):06x};">{word}</span> '
    
    st.markdown(f'<div style="text-align: center; padding: 2rem; background-color: #f8f9fa; border-radius: 10px;">{word_html}</div>', 
                unsafe_allow_html=True)
    
    # Recommendations
    st.subheader("💡 AI Recommendations")
    
    recommendations = [
        "Focus attention on financial impact concerns - 34% of negative sentiment",
        "Consider extending consultation period - high engagement rate detected",
        "Prepare FAQ for implementation timeline questions",
        "Schedule stakeholder meeting for technical category discussions"
    ]
    
    for i, rec in enumerate(recommendations, 1):
        st.markdown(f"**{i}.** {rec}")

def display_alerts_tab(data: Dict[str, Any]):
    """Display system alerts and notifications"""
    
    st.subheader("⚠️ System Alerts")
    
    # Demo alerts
    alerts = [
        {"type": "warning", "message": "High volume of comments detected in last hour", "time": "2 min ago"},
        {"type": "info", "message": "New AI model deployed successfully", "time": "1 hour ago"},
        {"type": "success", "message": "Daily backup completed", "time": "2 hours ago"},
        {"type": "error", "message": "Temporary email service interruption", "time": "3 hours ago", "resolved": True}
    ]
    
    alert_styles = {
        'error': {'bg': '#f8d7da', 'border': '#f5c6cb', 'icon': '🔴'},
        'warning': {'bg': '#fff3cd', 'border': '#ffeaa7', 'icon': '🟡'},
        'info': {'bg': '#d1ecf1', 'border': '#bee5eb', 'icon': '🔵'},
        'success': {'bg': '#d4edda', 'border': '#c3e6cb', 'icon': '🟢'}
    }
    
    for alert in alerts:
        style = alert_styles[alert['type']]
        resolved_text = " ✅ RESOLVED" if alert.get('resolved') else ""
        
        st.markdown(f"""
        <div style="background-color: {style['bg']}; border: 1px solid {style['border']}; padding: 1rem; border-radius: 5px; margin: 0.5rem 0;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span><strong>{style['icon']} {alert['type'].upper()}{resolved_text}</strong></span>
                <span style="font-size: 0.8em; color: #666;">{alert['time']}</span>
            </div>
            <p style="margin: 0.5rem 0 0 0;">{alert['message']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # System health
    st.subheader("🏥 System Health")
    
    health_metrics = {
        "CPU Usage": 45,
        "Memory Usage": 62,
        "Storage": 34,
        "API Response": 98
    }
    
    cols = st.columns(len(health_metrics))
    for i, (metric, value) in enumerate(health_metrics.items()):
        with cols[i]:
            color = "#2ecc71" if value < 70 else "#f39c12" if value < 90 else "#e74c3c"
            st.markdown(f"""
            <div style="text-align: center; padding: 1rem;">
                <h4>{metric}</h4>
                <div style="background-color: #ecf0f1; border-radius: 10px; height: 20px; margin: 10px 0;">
                    <div style="background-color: {color}; height: 100%; width: {value}%; border-radius: 10px;"></div>
                </div>
                <p><strong>{value}%</strong></p>
            </div>
            """, unsafe_allow_html=True)

def show_admin_panel():
    """Display admin control panel"""
    st.sidebar.subheader("🔧 Admin Controls")
    
    if st.sidebar.button("📊 Export All Data"):
        st.sidebar.success("Data export initiated!")
    
    if st.sidebar.button("🔄 Reset Cache"):
        st.sidebar.success("Cache cleared!")
    
    if st.sidebar.button("📧 Send Notifications"):
        st.sidebar.success("Notifications sent!")
    
    st.sidebar.selectbox("Log Level", ["INFO", "WARNING", "ERROR", "DEBUG"])
    
    st.sidebar.slider("Auto-refresh Interval", 10, 300, 30, help="Seconds")

if __name__ == "__main__":
    create_live_dashboard()