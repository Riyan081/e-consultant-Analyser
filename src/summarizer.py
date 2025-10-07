"""
Text Summarization Module for eConsultation Analyzer
Provides extractive and abstractive summarization capabilities
"""

import logging
import re
from typing import List, Dict, Union, Optional
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import PorterStemmer
from textblob import TextBlob
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.text_rank import TextRankSummarizer
from transformers import pipeline
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass

class TextSummarizer:
    """
    Comprehensive text summarization using multiple approaches:
    - Extractive summarization (LSA, LexRank, TextRank)
    - Abstractive summarization (Transformer-based)
    - Custom keyword-based summarization
    """
    
    def __init__(self, use_transformer: bool = True):
        self.logger = logging.getLogger(__name__)
        self.use_transformer = use_transformer
        self.stemmer = PorterStemmer()
        
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set()
        
        # Initialize transformer pipeline if requested
        self.transformer_pipeline = None
        if use_transformer:
            try:
                self.transformer_pipeline = pipeline(
                    "summarization",
                    model="facebook/bart-large-cnn",
                    tokenizer="facebook/bart-large-cnn"
                )
                self.logger.info("Transformer summarization model loaded successfully")
            except Exception as e:
                self.logger.warning(f"Failed to load transformer model: {e}")
                self.use_transformer = False
    
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text for summarization"""
        if not text:
            return ""
        
        # Remove extra whitespace and normalize
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters but keep sentence structure
        text = re.sub(r'[^\w\s.,!?;:()-]', '', text)
        
        return text
    
    def extract_key_sentences(self, text: str, num_sentences: int = 3) -> List[str]:
        """Extract key sentences using TF-IDF scoring"""
        if not text or len(text.strip()) < 50:
            return [text.strip()] if text.strip() else []
        
        try:
            sentences = sent_tokenize(text)
            if len(sentences) <= num_sentences:
                return sentences
            
            # Calculate sentence scores based on word frequency
            word_freq = Counter()
            
            for sentence in sentences:
                words = word_tokenize(sentence.lower())
                words = [word for word in words if word.isalnum() and word not in self.stop_words]
                for word in words:
                    word_freq[word] += 1
            
            # Score sentences
            sentence_scores = {}
            for i, sentence in enumerate(sentences):
                words = word_tokenize(sentence.lower())
                words = [word for word in words if word.isalnum() and word not in self.stop_words]
                
                if words:
                    sentence_scores[i] = sum(word_freq[word] for word in words) / len(words)
                else:
                    sentence_scores[i] = 0
            
            # Get top sentences
            top_sentence_indices = sorted(sentence_scores.keys(), 
                                        key=lambda i: sentence_scores[i], 
                                        reverse=True)[:num_sentences]
            top_sentence_indices.sort()  # Maintain original order
            
            return [sentences[i] for i in top_sentence_indices]
            
        except Exception as e:
            self.logger.error(f"Key sentence extraction failed: {e}")
            return [text[:200] + "..." if len(text) > 200 else text]
    
    def summarize_with_sumy(self, text: str, sentences_count: int = 3, method: str = 'lsa') -> str:
        """
        Generate extractive summary using Sumy library
        Methods: 'lsa', 'lexrank', 'textrank'
        """
        if not text or len(text.strip()) < 50:
            return text.strip()
        
        try:
            parser = PlaintextParser.from_string(text, Tokenizer("english"))
            
            if method == 'lsa':
                summarizer = LsaSummarizer()
            elif method == 'lexrank':
                summarizer = LexRankSummarizer()
            elif method == 'textrank':
                summarizer = TextRankSummarizer()
            else:
                summarizer = LsaSummarizer()
            
            summary_sentences = summarizer(parser.document, sentences_count)
            summary = ' '.join([str(sentence) for sentence in summary_sentences])
            
            return summary.strip()
            
        except Exception as e:
            self.logger.error(f"Sumy summarization failed: {e}")
            return self.extract_key_sentences(text, sentences_count)[0] if self.extract_key_sentences(text, sentences_count) else text[:200]
    
    def summarize_with_transformer(self, text: str, max_length: int = 150, min_length: int = 50) -> str:
        """Generate abstractive summary using transformer model"""
        if not self.transformer_pipeline or not text or len(text.strip()) < 50:
            return text.strip()
        
        try:
            # Truncate if too long for the model
            if len(text) > 1024:
                text = text[:1024]
            
            summary = self.transformer_pipeline(
                text,
                max_length=max_length,
                min_length=min_length,
                do_sample=False
            )
            
            return summary[0]['summary_text'].strip()
            
        except Exception as e:
            self.logger.error(f"Transformer summarization failed: {e}")
            return self.extract_key_sentences(text, 2)[0] if self.extract_key_sentences(text, 2) else text[:150]
    
    def summarize_single_comment(self, text: str, target_length: str = 'medium') -> Dict[str, str]:
        """
        Comprehensive summarization of a single comment
        
        Args:
            text: Input text to summarize
            target_length: 'short', 'medium', or 'long'
        """
        if not text or len(text.strip()) < 20:
            return {
                'original_length': len(text),
                'extractive_summary': text.strip(),
                'abstractive_summary': text.strip(),
                'key_sentences': [text.strip()] if text.strip() else [],
                'compression_ratio': 1.0
            }
        
        # Set parameters based on target length
        length_params = {
            'short': {'sentences': 1, 'max_len': 80, 'min_len': 30},
            'medium': {'sentences': 2, 'max_len': 150, 'min_len': 50},
            'long': {'sentences': 3, 'max_len': 250, 'min_len': 80}
        }
        
        params = length_params.get(target_length, length_params['medium'])
        
        # Preprocess text
        cleaned_text = self.preprocess_text(text)
        
        # Extract key sentences
        key_sentences = self.extract_key_sentences(cleaned_text, params['sentences'])
        
        # Generate extractive summary using LSA
        extractive_summary = self.summarize_with_sumy(
            cleaned_text, 
            params['sentences'], 
            method='lsa'
        )
        
        # Generate abstractive summary if transformer is available
        abstractive_summary = ""
        if self.use_transformer and len(cleaned_text) > 100:
            abstractive_summary = self.summarize_with_transformer(
                cleaned_text,
                max_length=params['max_len'],
                min_length=params['min_len']
            )
        
        if not abstractive_summary:
            abstractive_summary = extractive_summary
        
        # Calculate compression ratio
        original_length = len(text)
        summary_length = len(abstractive_summary if abstractive_summary else extractive_summary)
        compression_ratio = summary_length / original_length if original_length > 0 else 1.0
        
        return {
            'original_length': original_length,
            'extractive_summary': extractive_summary,
            'abstractive_summary': abstractive_summary,
            'key_sentences': key_sentences,
            'compression_ratio': round(compression_ratio, 3)
        }
    
    def summarize_batch_comments(self, comments: List[str], target_length: str = 'medium') -> List[Dict[str, Union[str, int, float]]]:
        """Summarize multiple comments in batch"""
        results = []
        total = len(comments)
        
        self.logger.info(f"Starting batch summarization of {total} comments")
        
        for i, comment in enumerate(comments):
            if i % 100 == 0:
                self.logger.info(f"Summarized {i}/{total} comments")
            
            summary_result = self.summarize_single_comment(comment, target_length)
            summary_result['id'] = i
            summary_result['original_text'] = comment[:100] + "..." if len(comment) > 100 else comment
            results.append(summary_result)
        
        self.logger.info(f"Completed batch summarization of {total} comments")
        return results
    
    def generate_overall_summary(self, comments: List[str], target_sentences: int = 5) -> Dict[str, Union[str, List[str], Dict]]:
        """
        Generate an overall summary of all comments combined
        """
        if not comments:
            return {
                'overall_summary': "",
                'key_themes': [],
                'most_common_concerns': [],
                'statistics': {}
            }
        
        # Combine all comments
        combined_text = " ".join([self.preprocess_text(comment) for comment in comments if comment])
        
        if not combined_text.strip():
            return {
                'overall_summary': "No valid comments to summarize.",
                'key_themes': [],
                'most_common_concerns': [],
                'statistics': {}
            }
        
        # Generate overall summary
        overall_summary = ""
        if len(combined_text) > 100:
            # Try different summarization methods
            methods = ['lsa', 'lexrank', 'textrank']
            summaries = []
            
            for method in methods:
                try:
                    summary = self.summarize_with_sumy(combined_text, target_sentences, method)
                    if summary and len(summary.strip()) > 50:
                        summaries.append(summary)
                except:
                    continue
            
            # Use the first successful summary or transformer summary
            if summaries:
                overall_summary = summaries[0]  # Use LSA by default
            
            # Try transformer if available and no good extractive summary
            if self.use_transformer and (not overall_summary or len(overall_summary) < 100):
                try:
                    transformer_summary = self.summarize_with_transformer(
                        combined_text[:1024],  # Truncate for transformer
                        max_length=300,
                        min_length=100
                    )
                    if transformer_summary and len(transformer_summary.strip()) > 50:
                        overall_summary = transformer_summary
                except:
                    pass
        
        if not overall_summary:
            overall_summary = combined_text[:500] + "..." if len(combined_text) > 500 else combined_text
        
        # Extract key themes (most common meaningful words)
        key_themes = self._extract_key_themes(combined_text)
        
        # Identify most common concerns (sentences with high frequency words)
        most_common_concerns = self._extract_common_concerns(comments)
        
        # Calculate statistics
        statistics = {
            'total_comments': len(comments),
            'total_characters': len(combined_text),
            'average_comment_length': sum(len(c) for c in comments) / len(comments) if comments else 0,
            'summary_compression_ratio': len(overall_summary) / len(combined_text) if combined_text else 0
        }
        
        return {
            'overall_summary': overall_summary,
            'key_themes': key_themes,
            'most_common_concerns': most_common_concerns,
            'statistics': {k: round(v, 2) if isinstance(v, float) else v for k, v in statistics.items()}
        }
    
    def _extract_key_themes(self, text: str, top_n: int = 10) -> List[Dict[str, Union[str, int]]]:
        """Extract key themes from text based on word frequency"""
        try:
            words = word_tokenize(text.lower())
            # Filter meaningful words
            meaningful_words = [
                word for word in words 
                if (word.isalnum() and 
                    len(word) > 3 and 
                    word not in self.stop_words and
                    not word.isdigit())
            ]
            
            # Count frequency
            word_freq = Counter(meaningful_words)
            top_words = word_freq.most_common(top_n)
            
            return [{'theme': word, 'frequency': freq} for word, freq in top_words]
            
        except Exception as e:
            self.logger.error(f"Theme extraction failed: {e}")
            return []
    
    def _extract_common_concerns(self, comments: List[str], top_n: int = 5) -> List[str]:
        """Extract most common concerns from comments"""
        try:
            # Find sentences that appear frequently or contain common keywords
            all_sentences = []
            for comment in comments:
                if comment and len(comment.strip()) > 20:
                    sentences = sent_tokenize(comment.strip())
                    all_sentences.extend(sentences)
            
            if len(all_sentences) <= top_n:
                return all_sentences[:top_n]
            
            # Score sentences based on length and common words
            sentence_scores = {}
            all_words = []
            for sentence in all_sentences:
                words = word_tokenize(sentence.lower())
                words = [w for w in words if w.isalnum() and w not in self.stop_words]
                all_words.extend(words)
            
            word_freq = Counter(all_words)
            
            for sentence in all_sentences:
                words = word_tokenize(sentence.lower())
                words = [w for w in words if w.isalnum() and w not in self.stop_words]
                
                if words and len(sentence) > 20:
                    # Score based on word frequency and sentence length
                    word_score = sum(word_freq[word] for word in words) / len(words)
                    length_penalty = min(len(sentence) / 100, 1.0)  # Prefer reasonable length
                    sentence_scores[sentence] = word_score * length_penalty
            
            # Get top sentences
            top_sentences = sorted(sentence_scores.keys(), 
                                 key=lambda s: sentence_scores[s], 
                                 reverse=True)[:top_n]
            
            return top_sentences
            
        except Exception as e:
            self.logger.error(f"Common concerns extraction failed: {e}")
            return comments[:top_n] if len(comments) >= top_n else comments

# Convenience functions
def summarize_comments(comments: List[str], 
                      target_length: str = 'medium',
                      use_transformer: bool = True) -> List[Dict]:
    """
    Convenience function to summarize a list of comments
    
    Args:
        comments: List of comment strings
        target_length: 'short', 'medium', or 'long'
        use_transformer: Whether to use transformer model
    
    Returns:
        List of summarization results
    """
    summarizer = TextSummarizer(use_transformer=use_transformer)
    return summarizer.summarize_batch_comments(comments, target_length)

def generate_overall_summary(comments: List[str], 
                           target_sentences: int = 5,
                           use_transformer: bool = True) -> Dict:
    """
    Generate overall summary from all comments
    
    Args:
        comments: List of comment strings
        target_sentences: Number of sentences for summary
        use_transformer: Whether to use transformer model
    
    Returns:
        Overall summary dictionary
    """
    summarizer = TextSummarizer(use_transformer=use_transformer)
    return summarizer.generate_overall_summary(comments, target_sentences)