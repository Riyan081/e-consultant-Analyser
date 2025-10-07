"""
Word Cloud Generation Module for eConsultation Analyzer
Creates visual representations of keyword density from stakeholder suggestions
"""

import logging
import re
from typing import List, Dict, Union, Optional, Tuple
from collections import Counter
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from pathlib import Path
import io
import base64

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass

class WordCloudGenerator:
    """
    Comprehensive word cloud generation with multiple visualization options:
    - Standard word clouds
    - Sentiment-based word clouds
    - Category-based word clouds
    - Frequency analysis charts
    """
    
    def __init__(self, output_dir: Optional[Path] = None):
        self.logger = logging.getLogger(__name__)
        self.output_dir = output_dir or Path.cwd() / "output"
        self.output_dir.mkdir(exist_ok=True)
        
        # Text preprocessing setup
        self.stemmer = PorterStemmer()
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set()
        
        # Add domain-specific stop words
        domain_stop_words = {
            'would', 'could', 'should', 'also', 'said', 'say', 'one', 'two', 'get',
            'go', 'make', 'may', 'many', 'much', 'see', 'use', 'used', 'using',
            'comment', 'comments', 'suggestion', 'suggestions', 'draft', 'amendment',
            'provision', 'provisions', 'section', 'sections', 'act', 'law'
        }
        self.stop_words.update(domain_stop_words)
        
        # Default word cloud configuration
        self.default_config = {
            'width': 1200,
            'height': 600,
            'background_color': 'white',
            'max_words': 200,
            'colormap': 'viridis',
            'relative_scaling': 0.5,
            'min_font_size': 10,
            'max_font_size': 100,
            'prefer_horizontal': 0.7,
            'scale': 1,
            'collocations': False
        }
    
    def preprocess_text(self, texts: List[str]) -> List[str]:
        """Clean and preprocess texts for word cloud generation"""
        processed_texts = []
        
        for text in texts:
            if not text or not isinstance(text, str):
                continue
            
            # Basic cleaning
            text = text.lower().strip()
            
            # Remove URLs and email addresses
            text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
            text = re.sub(r'\S+@\S+', '', text)
            
            # Remove special characters but keep spaces
            text = re.sub(r'[^a-zA-Z\s]', ' ', text)
            
            # Remove extra whitespace
            text = re.sub(r'\s+', ' ', text).strip()
            
            if len(text) > 10:  # Only keep meaningful text
                processed_texts.append(text)
        
        return processed_texts
    
    def extract_keywords(self, texts: List[str], 
                        min_word_length: int = 3,
                        max_words: int = 500) -> Dict[str, int]:
        """
        Extract and count keywords from texts
        
        Args:
            texts: List of text strings
            min_word_length: Minimum word length to include
            max_words: Maximum number of words to return
            
        Returns:
            Dictionary of word frequencies
        """
        if not texts:
            return {}
        
        # Preprocess texts
        processed_texts = self.preprocess_text(texts)
        
        # Extract all words
        all_words = []
        for text in processed_texts:
            try:
                words = word_tokenize(text)
                # Filter words
                filtered_words = [
                    word.lower() for word in words
                    if (word.isalpha() and 
                        len(word) >= min_word_length and 
                        word.lower() not in self.stop_words)
                ]
                all_words.extend(filtered_words)
            except Exception as e:
                self.logger.warning(f"Error tokenizing text: {e}")
                continue
        
        if not all_words:
            return {}
        
        # Count word frequencies
        word_freq = Counter(all_words)
        
        # Return top words
        return dict(word_freq.most_common(max_words))
    
    def generate_basic_wordcloud(self, texts: List[str], 
                                title: str = "Word Cloud",
                                config: Optional[Dict] = None) -> Tuple[WordCloud, str]:
        """
        Generate a basic word cloud from texts
        
        Args:
            texts: List of text strings
            title: Title for the word cloud
            config: Custom configuration dictionary
            
        Returns:
            Tuple of (WordCloud object, file path)
        """
        # Merge configurations
        wordcloud_config = {**self.default_config, **(config or {})}
        
        # Extract keywords
        word_frequencies = self.extract_keywords(texts, max_words=wordcloud_config['max_words'])
        
        if not word_frequencies:
            self.logger.warning("No words found for word cloud generation")
            return None, ""
        
        try:
            # Create WordCloud
            wordcloud = WordCloud(**wordcloud_config).generate_from_frequencies(word_frequencies)
            
            # Create figure
            plt.figure(figsize=(15, 8))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis('off')
            plt.title(title, fontsize=20, pad=20)
            plt.tight_layout(pad=0)
            
            # Save file
            filename = f"wordcloud_{title.lower().replace(' ', '_')}.png"
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            self.logger.info(f"Basic word cloud saved to {filepath}")
            return wordcloud, str(filepath)
            
        except Exception as e:
            self.logger.error(f"Error generating basic word cloud: {e}")
            return None, ""
    
    def generate_sentiment_wordcloud(self, texts: List[str], 
                                   sentiments: List[str],
                                   title: str = "Sentiment Word Cloud") -> List[Tuple[WordCloud, str]]:
        """
        Generate separate word clouds for different sentiments
        
        Args:
            texts: List of text strings
            sentiments: List of sentiment labels corresponding to texts
            title: Base title for word clouds
            
        Returns:
            List of tuples (WordCloud object, file path) for each sentiment
        """
        if len(texts) != len(sentiments):
            self.logger.error("Texts and sentiments lists must have the same length")
            return []
        
        results = []
        sentiment_groups = {}
        
        # Group texts by sentiment
        for text, sentiment in zip(texts, sentiments):
            if sentiment not in sentiment_groups:
                sentiment_groups[sentiment] = []
            sentiment_groups[sentiment].append(text)
        
        # Color schemes for different sentiments
        color_schemes = {
            'positive': 'Greens',
            'negative': 'Reds', 
            'neutral': 'Blues'
        }
        
        # Generate word cloud for each sentiment
        for sentiment, sentiment_texts in sentiment_groups.items():
            if not sentiment_texts:
                continue
                
            config = {
                **self.default_config,
                'colormap': color_schemes.get(sentiment, 'viridis')
            }
            
            sentiment_title = f"{title} - {sentiment.title()}"
            wordcloud, filepath = self.generate_basic_wordcloud(
                sentiment_texts, 
                sentiment_title, 
                config
            )
            
            if wordcloud:
                results.append((wordcloud, filepath))
        
        return results
    
    def generate_comparison_wordcloud(self, text_groups: Dict[str, List[str]],
                                    title: str = "Comparison Word Cloud") -> str:
        """
        Generate a comparison word cloud showing multiple categories side by side
        
        Args:
            text_groups: Dictionary with category names as keys and text lists as values
            title: Title for the comparison chart
            
        Returns:
            File path of the saved comparison chart
        """
        if not text_groups or len(text_groups) < 2:
            self.logger.warning("Need at least 2 text groups for comparison")
            return ""
        
        try:
            # Calculate layout based on number of groups
            num_groups = len(text_groups)
            cols = min(3, num_groups)
            rows = (num_groups + cols - 1) // cols
            
            fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
            if num_groups == 1:
                axes = [axes]
            elif rows == 1:
                axes = axes if isinstance(axes, (list, np.ndarray)) else [axes]
            else:
                axes = axes.flatten()
            
            # Color schemes for different groups
            color_schemes = ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'Blues', 'Greens', 'Reds']
            
            for idx, (category, texts) in enumerate(text_groups.items()):
                if idx >= len(axes):
                    break
                    
                # Extract keywords for this category
                word_frequencies = self.extract_keywords(texts, max_words=100)
                
                if word_frequencies:
                    # Create word cloud
                    config = {
                        **self.default_config,
                        'width': 400,
                        'height': 300,
                        'colormap': color_schemes[idx % len(color_schemes)]
                    }
                    
                    wordcloud = WordCloud(**config).generate_from_frequencies(word_frequencies)
                    
                    # Display on subplot
                    axes[idx].imshow(wordcloud, interpolation='bilinear')
                    axes[idx].axis('off')
                    axes[idx].set_title(f"{category}\n({len(texts)} comments)", fontsize=12)
                else:
                    axes[idx].text(0.5, 0.5, f"No words found\nfor {category}", 
                                 ha='center', va='center', transform=axes[idx].transAxes)
                    axes[idx].axis('off')
            
            # Hide unused subplots
            for idx in range(len(text_groups), len(axes)):
                axes[idx].axis('off')
            
            plt.suptitle(title, fontsize=16, y=0.98)
            plt.tight_layout()
            
            # Save file
            filename = f"comparison_wordcloud_{title.lower().replace(' ', '_')}.png"
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            self.logger.info(f"Comparison word cloud saved to {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Error generating comparison word cloud: {e}")
            return ""
    
    def generate_frequency_chart(self, texts: List[str], 
                               title: str = "Top Keywords",
                               top_n: int = 20) -> str:
        """
        Generate a horizontal bar chart of top keywords
        
        Args:
            texts: List of text strings
            title: Title for the chart
            top_n: Number of top keywords to display
            
        Returns:
            File path of the saved chart
        """
        try:
            # Extract keywords
            word_frequencies = self.extract_keywords(texts, max_words=top_n)
            
            if not word_frequencies:
                self.logger.warning("No keywords found for frequency chart")
                return ""
            
            # Prepare data
            words = list(word_frequencies.keys())[:top_n]
            frequencies = list(word_frequencies.values())[:top_n]
            
            # Create horizontal bar chart
            plt.figure(figsize=(12, max(8, len(words) * 0.4)))
            bars = plt.barh(range(len(words)), frequencies, color='steelblue')
            
            # Customize chart
            plt.yticks(range(len(words)), words)
            plt.xlabel('Frequency')
            plt.title(title, fontsize=16, pad=20)
            plt.gca().invert_yaxis()  # Show highest frequency at top
            
            # Add frequency labels on bars
            for i, (bar, freq) in enumerate(zip(bars, frequencies)):
                plt.text(bar.get_width() + max(frequencies) * 0.01, 
                        bar.get_y() + bar.get_height()/2, 
                        str(freq), va='center', ha='left')
            
            plt.tight_layout()
            
            # Save file
            filename = f"frequency_chart_{title.lower().replace(' ', '_')}.png"
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            self.logger.info(f"Frequency chart saved to {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Error generating frequency chart: {e}")
            return ""
    
    def generate_sentiment_frequency_chart(self, texts: List[str], 
                                         sentiments: List[str],
                                         title: str = "Keywords by Sentiment") -> str:
        """
        Generate a stacked bar chart showing keyword frequency by sentiment
        
        Args:
            texts: List of text strings
            sentiments: List of sentiment labels
            title: Title for the chart
            
        Returns:
            File path of the saved chart
        """
        if len(texts) != len(sentiments):
            self.logger.error("Texts and sentiments lists must have the same length")
            return ""
        
        try:
            # Group texts by sentiment
            sentiment_groups = {}
            for text, sentiment in zip(texts, sentiments):
                if sentiment not in sentiment_groups:
                    sentiment_groups[sentiment] = []
                sentiment_groups[sentiment].append(text)
            
            # Extract keywords for each sentiment
            sentiment_keywords = {}
            all_keywords = set()
            
            for sentiment, sentiment_texts in sentiment_groups.items():
                keywords = self.extract_keywords(sentiment_texts, max_words=50)
                sentiment_keywords[sentiment] = keywords
                all_keywords.update(keywords.keys())
            
            # Get top keywords overall
            overall_keywords = self.extract_keywords(texts, max_words=20)
            top_keywords = list(overall_keywords.keys())[:15]
            
            # Prepare data for stacked bar chart
            sentiment_names = list(sentiment_keywords.keys())
            data = {}
            
            for sentiment in sentiment_names:
                data[sentiment] = [sentiment_keywords[sentiment].get(keyword, 0) 
                                 for keyword in top_keywords]
            
            # Create stacked bar chart
            plt.figure(figsize=(14, 8))
            
            # Colors for different sentiments
            colors = {'positive': 'green', 'negative': 'red', 'neutral': 'blue'}
            bottom = np.zeros(len(top_keywords))
            
            for sentiment in sentiment_names:
                color = colors.get(sentiment, 'gray')
                plt.bar(top_keywords, data[sentiment], bottom=bottom, 
                       label=sentiment.title(), color=color, alpha=0.7)
                bottom += data[sentiment]
            
            plt.xlabel('Keywords')
            plt.ylabel('Frequency')
            plt.title(title, fontsize=16, pad=20)
            plt.xticks(rotation=45, ha='right')
            plt.legend()
            plt.tight_layout()
            
            # Save file
            filename = f"sentiment_frequency_{title.lower().replace(' ', '_')}.png"
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            self.logger.info(f"Sentiment frequency chart saved to {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Error generating sentiment frequency chart: {e}")
            return ""
    
    def generate_comprehensive_analysis(self, texts: List[str], 
                                      sentiments: Optional[List[str]] = None,
                                      categories: Optional[Dict[str, List[str]]] = None,
                                      title_prefix: str = "eConsultation Analysis") -> Dict[str, str]:
        """
        Generate a comprehensive set of word cloud visualizations
        
        Args:
            texts: List of text strings
            sentiments: Optional list of sentiment labels
            categories: Optional dictionary of categorized texts
            title_prefix: Prefix for all generated titles
            
        Returns:
            Dictionary mapping visualization type to file path
        """
        results = {}
        
        try:
            # Basic word cloud
            self.logger.info("Generating basic word cloud...")
            _, basic_path = self.generate_basic_wordcloud(texts, f"{title_prefix} - Overall")
            if basic_path:
                results['basic_wordcloud'] = basic_path
            
            # Frequency chart
            self.logger.info("Generating frequency chart...")
            freq_path = self.generate_frequency_chart(texts, f"{title_prefix} - Top Keywords")
            if freq_path:
                results['frequency_chart'] = freq_path
            
            # Sentiment-based visualizations
            if sentiments:
                self.logger.info("Generating sentiment word clouds...")
                sentiment_results = self.generate_sentiment_wordcloud(
                    texts, sentiments, f"{title_prefix} - Sentiment"
                )
                
                for i, (_, path) in enumerate(sentiment_results):
                    results[f'sentiment_wordcloud_{i}'] = path
                
                # Sentiment frequency chart
                self.logger.info("Generating sentiment frequency chart...")
                sent_freq_path = self.generate_sentiment_frequency_chart(
                    texts, sentiments, f"{title_prefix} - Keywords by Sentiment"
                )
                if sent_freq_path:
                    results['sentiment_frequency_chart'] = sent_freq_path
            
            # Category comparison
            if categories:
                self.logger.info("Generating category comparison...")
                comparison_path = self.generate_comparison_wordcloud(
                    categories, f"{title_prefix} - Category Comparison"
                )
                if comparison_path:
                    results['comparison_wordcloud'] = comparison_path
            
            self.logger.info(f"Generated {len(results)} visualizations")
            return results
            
        except Exception as e:
            self.logger.error(f"Error in comprehensive analysis: {e}")
            return results
    
    def get_word_statistics(self, texts: List[str]) -> Dict[str, Union[int, float, Dict]]:
        """
        Generate detailed statistics about words in the texts
        
        Args:
            texts: List of text strings
            
        Returns:
            Dictionary containing various statistics
        """
        try:
            processed_texts = self.preprocess_text(texts)
            word_frequencies = self.extract_keywords(texts, max_words=1000)
            
            if not word_frequencies:
                return {}
            
            # Calculate statistics
            total_words = sum(word_frequencies.values())
            unique_words = len(word_frequencies)
            most_common = list(word_frequencies.items())[:10]
            
            # Calculate word length statistics
            word_lengths = [len(word) for word in word_frequencies.keys()]
            avg_word_length = sum(word_lengths) / len(word_lengths) if word_lengths else 0
            
            # Calculate frequency distribution
            freq_values = list(word_frequencies.values())
            freq_distribution = Counter(freq_values)
            
            return {
                'total_words': total_words,
                'unique_words': unique_words,
                'average_word_length': round(avg_word_length, 2),
                'most_common_words': most_common,
                'frequency_distribution': dict(freq_distribution),
                'vocabulary_richness': round(unique_words / total_words, 3) if total_words > 0 else 0
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating word statistics: {e}")
            return {}

# Convenience functions
def generate_wordcloud(texts: List[str], 
                      title: str = "Word Cloud",
                      output_dir: Optional[Path] = None,
                      config: Optional[Dict] = None) -> str:
    """
    Convenience function to generate a basic word cloud
    
    Args:
        texts: List of text strings
        title: Title for the word cloud
        output_dir: Output directory for saved files
        config: Custom configuration
        
    Returns:
        File path of the generated word cloud
    """
    generator = WordCloudGenerator(output_dir)
    _, filepath = generator.generate_basic_wordcloud(texts, title, config)
    return filepath

def analyze_text_keywords(texts: List[str], 
                         sentiments: Optional[List[str]] = None,
                         output_dir: Optional[Path] = None) -> Dict[str, str]:
    """
    Convenience function for comprehensive keyword analysis
    
    Args:
        texts: List of text strings
        sentiments: Optional sentiment labels
        output_dir: Output directory for saved files
        
    Returns:
        Dictionary mapping visualization type to file path
    """
    generator = WordCloudGenerator(output_dir)
    return generator.generate_comprehensive_analysis(texts, sentiments)