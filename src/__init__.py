"""
eConsultation Analyzer Package
AI-powered analysis of consultation feedback with sentiment analysis, summarization, and visualization
"""

__version__ = "1.0.0"
__author__ = "eConsultation Analyzer Team"
__description__ = "AI-powered analysis of consultation feedback"

from econsultation_analyzer import eConsultationAnalyzer, analyze_econsultation_file
from sentiment_analyzer import SentimentAnalyzer, analyze_comments
from summarizer import TextSummarizer, summarize_comments, generate_overall_summary
from wordcloud_generator import WordCloudGenerator, generate_wordcloud, analyze_text_keywords
from data_processor import DataProcessor, load_and_process_data

__all__ = [
    'eConsultationAnalyzer',
    'analyze_econsultation_file',
    'SentimentAnalyzer',
    'analyze_comments',
    'TextSummarizer',
    'summarize_comments',
    'generate_overall_summary',
    'WordCloudGenerator',
    'generate_wordcloud',
    'analyze_text_keywords',
    'DataProcessor',
    'load_and_process_data'
]