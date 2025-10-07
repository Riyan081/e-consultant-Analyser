"""
Advanced Report Generator for eConsultation Analyzer
Generates comprehensive PDF reports and handles email notifications
"""

import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
import json

# PDF generation
try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.platypus import PageBreak, Image
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
    from reportlab.graphics.shapes import Drawing
    from reportlab.graphics.charts.piecharts import Pie
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    logging.warning("ReportLab not available. PDF generation disabled.")

# Email functionality
try:
    import smtplib
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText
    from email.mime.base import MIMEBase
    from email import encoders
    EMAIL_AVAILABLE = True
except ImportError:
    EMAIL_AVAILABLE = False

class ReportGenerator:
    """
    Advanced report generator for eConsultation analysis results
    """
    
    def __init__(self, output_dir: Optional[Path] = None):
        self.logger = logging.getLogger(__name__)
        self.output_dir = Path(output_dir) if output_dir else Path("reports")
        self.output_dir.mkdir(exist_ok=True)
        
        if not REPORTLAB_AVAILABLE:
            self.logger.warning("PDF generation not available without ReportLab")
    
    def generate_comprehensive_report(self, analysis_results: Dict[str, Any], 
                                    report_title: str = "eConsultation Analysis Report") -> str:
        """
        Generate a comprehensive PDF report from analysis results
        
        Args:
            analysis_results: Complete analysis results dictionary
            report_title: Title for the report
            
        Returns:
            Path to generated PDF file
        """
        if not REPORTLAB_AVAILABLE:
            raise Exception("PDF generation requires ReportLab library")
        
        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"consultation_report_{timestamp}.pdf"
        file_path = self.output_dir / filename
        
        try:
            # Create PDF document
            doc = SimpleDocTemplate(str(file_path), pagesize=A4,
                                  rightMargin=72, leftMargin=72,
                                  topMargin=72, bottomMargin=18)
            
            # Build story (content)
            story = []
            styles = getSampleStyleSheet()
            
            # Custom styles
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Title'],
                fontSize=24,
                spaceAfter=30,
                textColor=colors.darkblue,
                alignment=TA_CENTER
            )
            
            heading_style = ParagraphStyle(
                'CustomHeading',
                parent=styles['Heading1'],
                fontSize=16,
                spaceAfter=12,
                textColor=colors.darkblue,
                borderWidth=1,
                borderColor=colors.darkblue,
                borderPadding=5
            )
            
            # Title page
            story.append(Paragraph(report_title, title_style))
            story.append(Spacer(1, 20))
            story.append(Paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}", styles['Normal']))
            story.append(Spacer(1, 30))
            
            # Executive summary
            story.append(Paragraph("Executive Summary", heading_style))
            summary_text = self._generate_executive_summary(analysis_results)
            story.append(Paragraph(summary_text, styles['Normal']))
            story.append(Spacer(1, 20))
            
            # Key metrics table
            story.append(Paragraph("Key Metrics", heading_style))
            metrics_table = self._create_metrics_table(analysis_results)
            if metrics_table:
                story.append(metrics_table)
            story.append(Spacer(1, 20))
            
            # Sentiment analysis section
            if 'sentiment_analysis' in analysis_results:
                story.append(Paragraph("Sentiment Analysis Results", heading_style))
                sentiment_content = self._create_sentiment_section(analysis_results['sentiment_analysis'])
                story.extend(sentiment_content)
                story.append(Spacer(1, 20))
            
            # Text summarization section
            if 'summarization' in analysis_results:
                story.append(Paragraph("Text Summarization", heading_style))
                summary_content = self._create_summary_section(analysis_results['summarization'])
                story.extend(summary_content)
                story.append(Spacer(1, 20))
            
            # Category analysis
            if 'category_analysis' in analysis_results:
                story.append(Paragraph("Category Analysis", heading_style))
                category_content = self._create_category_section(analysis_results['category_analysis'])
                story.extend(category_content)
                story.append(Spacer(1, 20))
            
            # Advanced analytics
            if any(key in analysis_results for key in ['topic_analysis', 'clustering_analysis']):
                story.append(Paragraph("Advanced Analytics", heading_style))
                advanced_content = self._create_advanced_section(analysis_results)
                story.extend(advanced_content)
                story.append(Spacer(1, 20))
            
            # Insights and recommendations
            if 'insights_and_recommendations' in analysis_results:
                story.append(Paragraph("Insights & Recommendations", heading_style))
                insights_content = self._create_insights_section(analysis_results['insights_and_recommendations'])
                story.extend(insights_content)
            
            # Methodology appendix
            story.append(PageBreak())
            story.append(Paragraph("Methodology", heading_style))
            methodology_text = self._get_methodology_text()
            story.append(Paragraph(methodology_text, styles['Normal']))
            
            # Build PDF
            doc.build(story)
            
            self.logger.info(f"PDF report generated: {file_path}")
            return str(file_path)
            
        except Exception as e:
            self.logger.error(f"PDF generation failed: {e}")
            raise
    
    def _generate_executive_summary(self, results: Dict[str, Any]) -> str:
        """Generate executive summary text"""
        total_comments = results.get('total_comments', 0)
        
        summary_parts = [
            f"This report analyzes {total_comments:,} stakeholder comments from the eConsultation process.",
            "The analysis employs advanced AI techniques including sentiment analysis, text summarization, and topic modeling to extract meaningful insights from stakeholder feedback."
        ]
        
        # Add sentiment summary
        if 'sentiment_analysis' in results:
            sentiment_stats = results['sentiment_analysis']['overall_statistics']
            if 'sentiment_distribution' in sentiment_stats:
                ensemble = sentiment_stats['sentiment_distribution'].get('ensemble', {})
                if ensemble:
                    pos_pct = ensemble.get('positive', {}).get('percentage', 0)
                    neg_pct = ensemble.get('negative', {}).get('percentage', 0)
                    neu_pct = ensemble.get('neutral', {}).get('percentage', 0)
                    
                    sentiment_text = f"Overall sentiment distribution shows {pos_pct:.1f}% positive, {neg_pct:.1f}% negative, and {neu_pct:.1f}% neutral responses."
                    summary_parts.append(sentiment_text)
        
        # Add key findings
        if 'insights_and_recommendations' in results:
            insights = results['insights_and_recommendations']
            if 'key_findings' in insights and insights['key_findings']:
                key_finding = insights['key_findings'][0]
                summary_parts.append(f"Key finding: {key_finding}")
        
        return " ".join(summary_parts)
    
    def _create_metrics_table(self, results: Dict[str, Any]) -> Optional[Table]:
        """Create key metrics table"""
        try:
            data = [['Metric', 'Value']]
            
            # Basic metrics
            data.append(['Total Comments', f"{results.get('total_comments', 0):,}"])
            
            # Sentiment metrics
            if 'sentiment_analysis' in results:
                sentiment_stats = results['sentiment_analysis']['overall_statistics']
                data.append(['Average Comment Length', f"{sentiment_stats.get('average_length', 0):.0f} characters"])
                
                if 'sentiment_distribution' in sentiment_stats:
                    ensemble = sentiment_stats['sentiment_distribution'].get('ensemble', {})
                    for sentiment, info in ensemble.items():
                        data.append([f'{sentiment.title()} Comments', f"{info.get('count', 0)} ({info.get('percentage', 0):.1f}%)"])
            
            # Category metrics
            if 'category_analysis' in results:
                category_count = len(results['category_analysis'])
                data.append(['Categories Identified', str(category_count)])
            
            # Create table
            table = Table(data, colWidths=[2.5*inch, 2.5*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            
            return table
            
        except Exception as e:
            self.logger.warning(f"Could not create metrics table: {e}")
            return None
    
    def _create_sentiment_section(self, sentiment_data: Dict[str, Any]) -> List:
        """Create sentiment analysis section content"""
        content = []
        styles = getSampleStyleSheet()
        
        try:
            overall_stats = sentiment_data['overall_statistics']
            
            # Summary paragraph
            if 'sentiment_distribution' in overall_stats:
                ensemble = overall_stats['sentiment_distribution'].get('ensemble', {})
                if ensemble:
                    sentiment_text = "The sentiment analysis reveals the following distribution of stakeholder opinions: "
                    
                    for sentiment, data in ensemble.items():
                        count = data.get('count', 0)
                        percentage = data.get('percentage', 0)
                        sentiment_text += f"{sentiment} sentiment appears in {count} comments ({percentage:.1f}%), "
                    
                    sentiment_text = sentiment_text.rstrip(', ') + "."
                    content.append(Paragraph(sentiment_text, styles['Normal']))
                    content.append(Spacer(1, 12))
            
            # Method comparison table
            if 'sentiment_distribution' in overall_stats:
                methods_data = [['Method', 'Positive', 'Negative', 'Neutral']]
                
                for method, distribution in overall_stats['sentiment_distribution'].items():
                    row = [method.upper()]
                    for sentiment in ['positive', 'negative', 'neutral']:
                        if sentiment in distribution:
                            pct = distribution[sentiment].get('percentage', 0)
                            row.append(f"{pct:.1f}%")
                        else:
                            row.append("N/A")
                    methods_data.append(row)
                
                methods_table = Table(methods_data, colWidths=[1.2*inch, 1.2*inch, 1.2*inch, 1.2*inch])
                methods_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 10),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.lightgrey),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                
                content.append(Paragraph("Sentiment Analysis Methods Comparison:", styles['Heading3']))
                content.append(methods_table)
                content.append(Spacer(1, 12))
            
        except Exception as e:
            self.logger.warning(f"Error creating sentiment section: {e}")
            content.append(Paragraph("Sentiment analysis data could not be processed.", styles['Normal']))
        
        return content
    
    def _create_summary_section(self, summary_data: Dict[str, Any]) -> List:
        """Create text summarization section"""
        content = []
        styles = getSampleStyleSheet()
        
        try:
            overall_summary = summary_data.get('overall_summary', {})
            
            # Main summary
            if overall_summary.get('overall_summary'):
                content.append(Paragraph("Key Themes Summary:", styles['Heading3']))
                content.append(Paragraph(overall_summary['overall_summary'], styles['Normal']))
                content.append(Spacer(1, 12))
            
            # Key themes table
            if overall_summary.get('key_themes'):
                themes_data = [['Theme', 'Frequency', 'Relevance']]
                
                for theme_info in overall_summary['key_themes'][:10]:  # Top 10 themes
                    theme = theme_info.get('theme', 'Unknown')
                    frequency = theme_info.get('frequency', 0)
                    relevance = theme_info.get('relevance_score', 0)
                    themes_data.append([theme.title(), str(frequency), f"{relevance:.2f}"])
                
                themes_table = Table(themes_data, colWidths=[2*inch, 1*inch, 1*inch])
                themes_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.darkgreen),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 10),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.lightgreen),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                
                content.append(Paragraph("Most Frequent Themes:", styles['Heading3']))
                content.append(themes_table)
                content.append(Spacer(1, 12))
            
            # Common concerns
            if overall_summary.get('most_common_concerns'):
                content.append(Paragraph("Most Common Concerns:", styles['Heading3']))
                for i, concern in enumerate(overall_summary['most_common_concerns'][:5], 1):
                    content.append(Paragraph(f"{i}. {concern}", styles['Normal']))
                content.append(Spacer(1, 12))
                
        except Exception as e:
            self.logger.warning(f"Error creating summary section: {e}")
            content.append(Paragraph("Summary data could not be processed.", styles['Normal']))
        
        return content
    
    def _create_category_section(self, category_data: Dict[str, Any]) -> List:
        """Create category analysis section"""
        content = []
        styles = getSampleStyleSheet()
        
        try:
            # Category overview table
            cat_data = [['Category', 'Comments', 'Avg Sentiment']]
            
            for category, analysis in category_data.items():
                comment_count = analysis.get('comment_count', 0)
                
                # Calculate average sentiment
                sentiment_stats = analysis.get('sentiment_statistics', {})
                ensemble_dist = sentiment_stats.get('sentiment_distribution', {}).get('ensemble', {})
                avg_sentiment = "N/A"
                
                if ensemble_dist:
                    pos_pct = ensemble_dist.get('positive', {}).get('percentage', 0)
                    neg_pct = ensemble_dist.get('negative', {}).get('percentage', 0)
                    
                    if pos_pct > neg_pct:
                        avg_sentiment = "Positive"
                    elif neg_pct > pos_pct:
                        avg_sentiment = "Negative"
                    else:
                        avg_sentiment = "Neutral"
                
                cat_data.append([category.title(), str(comment_count), avg_sentiment])
            
            cat_table = Table(cat_data, colWidths=[1.5*inch, 1*inch, 1.5*inch])
            cat_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.darkorange),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
                ('BACKGROUND', (0, 1), (-1, -1), colors.lightyellow),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            
            content.append(cat_table)
            content.append(Spacer(1, 12))
            
            # Category-specific insights
            content.append(Paragraph("Category-Specific Analysis:", styles['Heading3']))
            for category, analysis in list(category_data.items())[:3]:  # Top 3 categories
                content.append(Paragraph(f"**{category.title()}**", styles['Heading4']))
                
                comment_count = analysis.get('comment_count', 0)
                content.append(Paragraph(f"This category contains {comment_count} comments representing stakeholder feedback on {category.lower()}-related topics.", styles['Normal']))
                content.append(Spacer(1, 8))
            
        except Exception as e:
            self.logger.warning(f"Error creating category section: {e}")
            content.append(Paragraph("Category analysis data could not be processed.", styles['Normal']))
        
        return content
    
    def _create_advanced_section(self, results: Dict[str, Any]) -> List:
        """Create advanced analytics section"""
        content = []
        styles = getSampleStyleSheet()
        
        # Topic modeling
        if 'topic_analysis' in results:
            content.append(Paragraph("Topic Modeling Results:", styles['Heading3']))
            topic_data = results['topic_analysis']
            
            if 'topics' in topic_data:
                for i, topic in enumerate(topic_data['topics'][:5]):  # Top 5 topics
                    content.append(Paragraph(f"Topic {i+1}: {', '.join(topic['dominant_words'][:5])}", styles['Heading4']))
                    content.append(Spacer(1, 6))
            
            content.append(Spacer(1, 12))
        
        # Clustering results
        if 'clustering_analysis' in results:
            content.append(Paragraph("Comment Clustering Analysis:", styles['Heading3']))
            cluster_data = results['clustering_analysis']
            
            n_clusters = cluster_data.get('n_clusters', 0)
            content.append(Paragraph(f"The analysis identified {n_clusters} distinct clusters of similar comments.", styles['Normal']))
            content.append(Spacer(1, 12))
        
        return content
    
    def _create_insights_section(self, insights_data: Dict[str, Any]) -> List:
        """Create insights and recommendations section"""
        content = []
        styles = getSampleStyleSheet()
        
        try:
            # Key findings
            if insights_data.get('key_findings'):
                content.append(Paragraph("Key Findings:", styles['Heading3']))
                for finding in insights_data['key_findings'][:5]:
                    content.append(Paragraph(f"• {finding}", styles['Normal']))
                content.append(Spacer(1, 12))
            
            # Recommendations
            if insights_data.get('recommendations'):
                content.append(Paragraph("Recommendations:", styles['Heading3']))
                for i, rec in enumerate(insights_data['recommendations'][:5], 1):
                    content.append(Paragraph(f"{i}. {rec}", styles['Normal']))
                content.append(Spacer(1, 12))
            
            # Sentiment insights
            if insights_data.get('sentiment_insights'):
                content.append(Paragraph("Sentiment Insights:", styles['Heading3']))
                for insight in insights_data['sentiment_insights'][:3]:
                    content.append(Paragraph(f"• {insight}", styles['Normal']))
                content.append(Spacer(1, 12))
                
        except Exception as e:
            self.logger.warning(f"Error creating insights section: {e}")
            content.append(Paragraph("Insights data could not be processed.", styles['Normal']))
        
        return content
    
    def _get_methodology_text(self) -> str:
        """Get methodology description"""
        return """
        This analysis employed multiple advanced AI and machine learning techniques:
        
        1. Sentiment Analysis: Multi-method approach combining VADER (lexicon-based), TextBlob (rule-based), 
        and transformer models (BERT-based) for comprehensive sentiment classification.
        
        2. Text Summarization: Both extractive (LSA, LexRank, TextRank) and abstractive (BART) methods 
        to identify key themes and generate concise summaries.
        
        3. Topic Modeling: Latent Dirichlet Allocation (LDA) and Non-negative Matrix Factorization (NMF) 
        to discover hidden topics in the consultation feedback.
        
        4. Comment Clustering: K-means and DBSCAN algorithms to group similar comments and identify 
        common concerns or themes.
        
        5. Word Cloud Analysis: TF-IDF based frequency analysis to visualize the most important terms 
        and concepts mentioned by stakeholders.
        
        All methods were applied with preprocessing including text cleaning, stopword removal, 
        and lemmatization to ensure high-quality results.
        """
    
    def send_report_email(self, report_path: str, recipients: List[str], 
                         subject: str = "eConsultation Analysis Report",
                         smtp_server: str = "localhost", smtp_port: int = 587,
                         username: str = "", password: str = "") -> bool:
        """
        Send the generated report via email
        
        Args:
            report_path: Path to the PDF report file
            recipients: List of email addresses
            subject: Email subject
            smtp_server: SMTP server address
            smtp_port: SMTP server port
            username: SMTP username
            password: SMTP password
            
        Returns:
            True if successful, False otherwise
        """
        if not EMAIL_AVAILABLE:
            self.logger.error("Email functionality not available")
            return False
        
        try:
            # Create message
            msg = MIMEMultipart()
            msg['From'] = username
            msg['To'] = ", ".join(recipients)
            msg['Subject'] = subject
            
            # Email body
            body = f"""
            Dear Stakeholder,
            
            Please find attached the comprehensive eConsultation analysis report generated on {datetime.now().strftime('%B %d, %Y')}.
            
            This report contains detailed insights from stakeholder feedback including:
            - Sentiment analysis results
            - Key themes and topics
            - Category-based analysis
            - AI-generated recommendations
            
            If you have any questions about the analysis or need additional information, please don't hesitate to reach out.
            
            Best regards,
            eConsultation Analysis Team
            """
            
            msg.attach(MIMEText(body, 'plain'))
            
            # Attach PDF
            with open(report_path, "rb") as attachment:
                part = MIMEBase('application', 'octet-stream')
                part.set_payload(attachment.read())
                
            encoders.encode_base64(part)
            part.add_header(
                'Content-Disposition',
                f'attachment; filename= {Path(report_path).name}',
            )
            msg.attach(part)
            
            # Send email
            server = smtplib.SMTP(smtp_server, smtp_port)
            server.starttls()
            if username and password:
                server.login(username, password)
            
            text = msg.as_string()
            server.sendmail(username, recipients, text)
            server.quit()
            
            self.logger.info(f"Report emailed successfully to {len(recipients)} recipients")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to send email: {e}")
            return False

# Global report generator instance
report_generator = ReportGenerator()