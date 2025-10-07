"""
Main eConsultation Analyzer Module
Coordinates sentiment analysis, summarization, and word cloud generation
"""

import logging
from typing import List, Dict, Union, Optional, Tuple, Any
from pathlib import Path
import pandas as pd
from datetime import datetime
import json

from data_processor import DataProcessor, extract_comments_list, get_comments_by_category
from sentiment_analyzer import SentimentAnalyzer
from summarizer import TextSummarizer
from wordcloud_generator import WordCloudGenerator

class eConsultationAnalyzer:
    """
    Main analyzer class that orchestrates the complete analysis pipeline:
    - Data loading and preprocessing
    - Sentiment analysis
    - Text summarization
    - Word cloud generation
    - Comprehensive reporting
    """
    
    def __init__(self, output_dir: Optional[Path] = None, use_transformer: bool = True):
        """
        Initialize the analyzer with all required components
        
        Args:
            output_dir: Directory for saving outputs
            use_transformer: Whether to use transformer models
        """
        self.logger = logging.getLogger(__name__)
        self.output_dir = Path(output_dir) if output_dir else Path.cwd() / "output"
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.data_processor = DataProcessor()
        self.sentiment_analyzer = SentimentAnalyzer(use_transformer=use_transformer)
        self.summarizer = TextSummarizer(use_transformer=use_transformer)
        self.wordcloud_generator = WordCloudGenerator(output_dir=self.output_dir)
        
        self.logger.info("eConsultation Analyzer initialized successfully")
    
    def analyze_from_file(self, file_path: Union[str, Path],
                         auto_categorize: bool = True,
                         generate_wordclouds: bool = True,
                         summary_length: str = 'medium',
                         **load_kwargs) -> Dict[str, Any]:
        """
        Complete analysis pipeline starting from a data file
        
        Args:
            file_path: Path to data file (CSV, JSON, Excel, TXT)
            auto_categorize: Whether to auto-categorize comments
            generate_wordclouds: Whether to generate word cloud visualizations
            summary_length: Target length for summaries ('short', 'medium', 'long')
            **load_kwargs: Additional arguments for data loading
            
        Returns:
            Comprehensive analysis results dictionary
        """
        self.logger.info(f"Starting complete analysis for {file_path}")
        
        try:
            # Step 1: Load and process data
            self.logger.info("Step 1: Loading and processing data...")
            df, processing_report = self.data_processor.process_data(
                file_path, auto_categorize=auto_categorize, **load_kwargs
            )
            
            # Step 2: Extract comments
            comments = extract_comments_list(df)
            if not comments:
                raise ValueError("No valid comments found in the data")
            
            # Step 3: Perform analysis
            analysis_results = self.analyze_comments(
                comments=comments,
                df=df,
                generate_wordclouds=generate_wordclouds,
                summary_length=summary_length
            )
            
            # Step 4: Add processing information
            analysis_results['data_processing'] = processing_report
            analysis_results['analysis_timestamp'] = datetime.now().isoformat()
            analysis_results['source_file'] = str(file_path)
            
            self.logger.info("Complete analysis finished successfully")
            return analysis_results
            
        except Exception as e:
            self.logger.error(f"Analysis failed: {e}")
            raise
    
    def analyze_comments(self, comments: List[str],
                        df: Optional[pd.DataFrame] = None,
                        generate_wordclouds: bool = True,
                        summary_length: str = 'medium') -> Dict[str, Any]:
        """
        Analyze a list of comments with sentiment, summarization, and visualization
        
        Args:
            comments: List of comment strings
            df: Optional DataFrame with additional metadata
            generate_wordclouds: Whether to generate word cloud visualizations
            summary_length: Target length for summaries
            
        Returns:
            Comprehensive analysis results
        """
        self.logger.info(f"Analyzing {len(comments)} comments...")
        
        results = {
            'total_comments': len(comments),
            'analysis_timestamp': datetime.now().isoformat()
        }
        
        try:
            # Step 1: Sentiment Analysis
            self.logger.info("Performing sentiment analysis...")
            sentiment_results = self.sentiment_analyzer.analyze_batch(comments)
            sentiment_stats = self.sentiment_analyzer.get_overall_sentiment_stats(sentiment_results)
            
            results['sentiment_analysis'] = {
                'individual_results': sentiment_results,
                'overall_statistics': sentiment_stats
            }
            
            # Extract sentiments for other analyses
            sentiments = [r['ensemble']['sentiment'] for r in sentiment_results if 'ensemble' in r]
            
            # Step 2: Text Summarization
            self.logger.info("Generating summaries...")
            summary_results = self.summarizer.summarize_batch_comments(comments, target_length=summary_length)
            overall_summary = self.summarizer.generate_overall_summary(comments)
            
            results['summarization'] = {
                'individual_summaries': summary_results,
                'overall_summary': overall_summary
            }
            
            # Step 3: Word Cloud Generation
            if generate_wordclouds:
                self.logger.info("Generating word clouds and visualizations...")
                
                # Generate comprehensive visualizations
                wordcloud_results = self.wordcloud_generator.generate_comprehensive_analysis(
                    comments, 
                    sentiments if sentiments else None,
                    title_prefix="eConsultation Analysis"
                )
                
                # Generate word statistics
                word_stats = self.wordcloud_generator.get_word_statistics(comments)
                
                results['visualizations'] = {
                    'wordcloud_files': wordcloud_results,
                    'word_statistics': word_stats
                }
            
            # Step 4: Category-based analysis (if available)
            if df is not None and 'category' in df.columns:
                self.logger.info("Performing category-based analysis...")
                category_analysis = self._analyze_by_category(df, sentiments if sentiments else None)
                results['category_analysis'] = category_analysis
            
            # Step 5: Generate insights and recommendations
            insights = self._generate_insights(results)
            results['insights_and_recommendations'] = insights
            
            self.logger.info("Comment analysis completed successfully")
            return results
            
        except Exception as e:
            self.logger.error(f"Comment analysis failed: {e}")
            raise
    
    def _analyze_by_category(self, df: pd.DataFrame, sentiments: Optional[List[str]] = None) -> Dict[str, Any]:
        """Perform detailed analysis by category"""
        category_results = {}
        
        # Get comments by category
        comments_by_category = get_comments_by_category(df)
        
        for category, category_comments in comments_by_category.items():
            if not category_comments:
                continue
            
            self.logger.info(f"Analyzing category: {category} ({len(category_comments)} comments)")
            
            # Sentiment analysis for category
            category_sentiment_results = self.sentiment_analyzer.analyze_batch(category_comments)
            category_sentiment_stats = self.sentiment_analyzer.get_overall_sentiment_stats(category_sentiment_results)
            
            # Summarization for category
            category_summary = self.summarizer.generate_overall_summary(category_comments, target_sentences=3)
            
            # Word statistics for category
            category_word_stats = self.wordcloud_generator.get_word_statistics(category_comments)
            
            category_results[category] = {
                'comment_count': len(category_comments),
                'sentiment_statistics': category_sentiment_stats,
                'summary': category_summary,
                'word_statistics': category_word_stats
            }
        
        return category_results
    
    def _generate_insights(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate insights and recommendations based on analysis results"""
        insights = {
            'key_findings': [],
            'sentiment_insights': [],
            'content_insights': [],
            'recommendations': []
        }
        
        try:
            # Sentiment insights
            if 'sentiment_analysis' in results:
                sentiment_stats = results['sentiment_analysis']['overall_statistics']
                
                if 'sentiment_distribution' in sentiment_stats:
                    ensemble_dist = sentiment_stats['sentiment_distribution'].get('ensemble', {})
                    
                    # Overall sentiment insight
                    if ensemble_dist:
                        dominant_sentiment = max(ensemble_dist.keys(), key=lambda k: ensemble_dist[k]['percentage'])
                        insights['key_findings'].append(
                            f"Overall sentiment is predominantly {dominant_sentiment} "
                            f"({ensemble_dist[dominant_sentiment]['percentage']}% of comments)"
                        )
                    
                    # Specific sentiment insights
                    positive_pct = ensemble_dist.get('positive', {}).get('percentage', 0)
                    negative_pct = ensemble_dist.get('negative', {}).get('percentage', 0)
                    neutral_pct = ensemble_dist.get('neutral', {}).get('percentage', 0)
                    
                    if negative_pct > 40:
                        insights['sentiment_insights'].append(
                            f"High negative sentiment ({negative_pct}%) indicates significant concerns from stakeholders"
                        )
                        insights['recommendations'].append(
                            "Priority should be given to addressing the concerns raised in negative comments"
                        )
                    
                    if positive_pct > 60:
                        insights['sentiment_insights'].append(
                            f"Strong positive sentiment ({positive_pct}%) suggests good stakeholder approval"
                        )
                    
                    if neutral_pct > 50:
                        insights['sentiment_insights'].append(
                            f"High neutral sentiment ({neutral_pct}%) suggests mixed or moderate opinions"
                        )
            
            # Content insights
            if 'summarization' in results:
                overall_summary = results['summarization']['overall_summary']
                
                if 'key_themes' in overall_summary:
                    top_themes = overall_summary['key_themes'][:5]
                    if top_themes:
                        theme_words = [theme['theme'] for theme in top_themes]
                        insights['content_insights'].append(
                            f"Top discussion themes: {', '.join(theme_words)}"
                        )
                
                if 'statistics' in overall_summary:
                    stats = overall_summary['statistics']
                    avg_length = stats.get('average_comment_length', 0)
                    
                    if avg_length > 500:
                        insights['content_insights'].append(
                            f"Comments are detailed (avg. {avg_length:.0f} characters), indicating engaged stakeholders"
                        )
                    elif avg_length < 100:
                        insights['content_insights'].append(
                            f"Comments are brief (avg. {avg_length:.0f} characters), suggesting quick feedback"
                        )
            
            # Category-specific insights
            if 'category_analysis' in results:
                category_analysis = results['category_analysis']
                
                # Find category with most negative sentiment
                most_negative_category = None
                highest_negative_pct = 0
                
                for category, analysis in category_analysis.items():
                    sentiment_dist = analysis.get('sentiment_statistics', {}).get('sentiment_distribution', {})
                    ensemble_dist = sentiment_dist.get('ensemble', {})
                    negative_pct = ensemble_dist.get('negative', {}).get('percentage', 0)
                    
                    if negative_pct > highest_negative_pct:
                        highest_negative_pct = negative_pct
                        most_negative_category = category
                
                if most_negative_category and highest_negative_pct > 30:
                    insights['content_insights'].append(
                        f"Category '{most_negative_category}' has the highest negative sentiment ({highest_negative_pct}%)"
                    )
                    insights['recommendations'].append(
                        f"Focus attention on issues in the '{most_negative_category}' category"
                    )
            
            # General recommendations
            total_comments = results.get('total_comments', 0)
            if total_comments > 1000:
                insights['recommendations'].append(
                    "Large volume of feedback suggests high stakeholder engagement - consider detailed response document"
                )
            elif total_comments < 50:
                insights['recommendations'].append(
                    "Low comment volume - consider extending consultation period or broader outreach"
                )
            
            insights['recommendations'].extend([
                "Use the generated summaries to identify common themes and concerns",
                "Review individual high-impact comments identified through sentiment analysis",
                "Consider the word cloud visualizations to understand stakeholder priorities"
            ])
            
        except Exception as e:
            self.logger.error(f"Error generating insights: {e}")
            insights['error'] = str(e)
        
        return insights
    
    def export_results(self, results: Dict[str, Any], 
                      output_filename: str = "econsultation_analysis",
                      formats: List[str] = ['json']) -> Dict[str, str]:
        """
        Export analysis results to various formats
        
        Args:
            results: Analysis results dictionary
            output_filename: Base filename for outputs
            formats: List of formats to export ('json', 'csv', 'excel')
            
        Returns:
            Dictionary mapping format to file path
        """
        exported_files = {}
        
        try:
            for format_type in formats:
                if format_type == 'json':
                    # Export full results as JSON
                    json_path = self.output_dir / f"{output_filename}.json"
                    with open(json_path, 'w', encoding='utf-8') as f:
                        json.dump(results, f, indent=2, default=str)
                    exported_files['json'] = str(json_path)
                
                elif format_type == 'csv':
                    # Export summary data as CSV
                    summary_data = []
                    
                    if 'sentiment_analysis' in results:
                        individual_results = results['sentiment_analysis']['individual_results']
                        for result in individual_results:
                            row = {
                                'id': result.get('id', ''),
                                'text_preview': result.get('text', '')[:100],
                                'length': result.get('length', 0),
                                'sentiment': result.get('ensemble', {}).get('sentiment', ''),
                                'confidence': result.get('ensemble', {}).get('confidence', 0),
                                'vader_compound': result.get('vader', {}).get('compound', 0),
                                'textblob_polarity': result.get('textblob', {}).get('polarity', 0)
                            }
                            summary_data.append(row)
                    
                    if summary_data:
                        df_summary = pd.DataFrame(summary_data)
                        csv_path = self.output_dir / f"{output_filename}_summary.csv"
                        df_summary.to_csv(csv_path, index=False)
                        exported_files['csv'] = str(csv_path)
                
                elif format_type == 'excel':
                    # Export multi-sheet Excel file
                    excel_path = self.output_dir / f"{output_filename}.xlsx"
                    
                    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                        # Summary sheet
                        if 'sentiment_analysis' in results:
                            individual_results = results['sentiment_analysis']['individual_results']
                            summary_data = []
                            for result in individual_results:
                                row = {
                                    'ID': result.get('id', ''),
                                    'Text_Preview': result.get('text', '')[:200],
                                    'Length': result.get('length', 0),
                                    'Sentiment': result.get('ensemble', {}).get('sentiment', ''),
                                    'Confidence': result.get('ensemble', {}).get('confidence', 0)
                                }
                                summary_data.append(row)
                            
                            df_summary = pd.DataFrame(summary_data)
                            df_summary.to_excel(writer, sheet_name='Sentiment_Analysis', index=False)
                        
                        # Statistics sheet
                        if 'sentiment_analysis' in results and 'overall_statistics' in results['sentiment_analysis']:
                            stats = results['sentiment_analysis']['overall_statistics']
                            stats_data = [
                                {'Metric': 'Total Comments', 'Value': stats.get('total_comments', 0)},
                                {'Metric': 'Average Length', 'Value': stats.get('average_length', 0)}
                            ]
                            
                            # Add sentiment distribution
                            if 'sentiment_distribution' in stats:
                                for method, distribution in stats['sentiment_distribution'].items():
                                    for sentiment, data in distribution.items():
                                        stats_data.append({
                                            'Metric': f'{method.title()} {sentiment.title()} Count',
                                            'Value': data['count']
                                        })
                                        stats_data.append({
                                            'Metric': f'{method.title()} {sentiment.title()} Percentage',
                                            'Value': f"{data['percentage']}%"
                                        })
                            
                            df_stats = pd.DataFrame(stats_data)
                            df_stats.to_excel(writer, sheet_name='Statistics', index=False)
                    
                    exported_files['excel'] = str(excel_path)
            
            self.logger.info(f"Results exported to {len(exported_files)} formats")
            return exported_files
            
        except Exception as e:
            self.logger.error(f"Error exporting results: {e}")
            raise
    
    def generate_report_summary(self, results: Dict[str, Any]) -> str:
        """Generate a human-readable summary report"""
        try:
            report_lines = []
            report_lines.append("=" * 60)
            report_lines.append("eConsultation Analysis Report Summary")
            report_lines.append("=" * 60)
            report_lines.append("")
            
            # Basic information
            total_comments = results.get('total_comments', 0)
            report_lines.append(f"Total Comments Analyzed: {total_comments}")
            report_lines.append(f"Analysis Date: {results.get('analysis_timestamp', 'N/A')}")
            
            if 'source_file' in results:
                report_lines.append(f"Source File: {results['source_file']}")
            
            report_lines.append("")
            
            # Sentiment Analysis Summary
            if 'sentiment_analysis' in results:
                report_lines.append("SENTIMENT ANALYSIS SUMMARY")
                report_lines.append("-" * 30)
                
                overall_stats = results['sentiment_analysis']['overall_statistics']
                if 'sentiment_distribution' in overall_stats:
                    ensemble_dist = overall_stats['sentiment_distribution'].get('ensemble', {})
                    for sentiment, data in ensemble_dist.items():
                        report_lines.append(f"{sentiment.title()}: {data['count']} comments ({data['percentage']}%)")
                
                report_lines.append("")
            
            # Key Insights
            if 'insights_and_recommendations' in results:
                insights = results['insights_and_recommendations']
                
                if insights.get('key_findings'):
                    report_lines.append("KEY FINDINGS")
                    report_lines.append("-" * 15)
                    for finding in insights['key_findings']:
                        report_lines.append(f"• {finding}")
                    report_lines.append("")
                
                if insights.get('recommendations'):
                    report_lines.append("RECOMMENDATIONS")
                    report_lines.append("-" * 18)
                    for rec in insights['recommendations'][:5]:  # Top 5 recommendations
                        report_lines.append(f"• {rec}")
                    report_lines.append("")
            
            # Overall Summary
            if 'summarization' in results and 'overall_summary' in results['summarization']:
                overall_summary = results['summarization']['overall_summary']['overall_summary']
                if overall_summary:
                    report_lines.append("OVERALL SUMMARY")
                    report_lines.append("-" * 17)
                    report_lines.append(overall_summary)
                    report_lines.append("")
            
            report_lines.append("=" * 60)
            
            return "\n".join(report_lines)
            
        except Exception as e:
            self.logger.error(f"Error generating report summary: {e}")
            return f"Error generating report summary: {e}"

# Convenience function for quick analysis
def analyze_econsultation_file(file_path: Union[str, Path],
                              output_dir: Optional[Path] = None,
                              use_transformer: bool = True,
                              export_formats: List[str] = ['json', 'csv'],
                              **kwargs) -> Dict[str, Any]:
    """
    Convenience function for complete eConsultation analysis
    
    Args:
        file_path: Path to data file
        output_dir: Output directory for results
        use_transformer: Whether to use transformer models
        export_formats: Formats to export results
        **kwargs: Additional analysis arguments
        
    Returns:
        Complete analysis results
    """
    analyzer = eConsultationAnalyzer(output_dir=output_dir, use_transformer=use_transformer)
    results = analyzer.analyze_from_file(file_path, **kwargs)
    
    # Export results
    exported_files = analyzer.export_results(results, formats=export_formats)
    results['exported_files'] = exported_files
    
    # Generate and save report summary
    report_summary = analyzer.generate_report_summary(results)
    if output_dir:
        report_path = Path(output_dir) / "analysis_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_summary)
        results['report_summary_file'] = str(report_path)
    
    return results