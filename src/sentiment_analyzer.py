"""
Sentiment Analysis Module for eConsultation Analyzer
Provides multiple sentiment analysis approaches for comprehensive analysis
"""

import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Union, Tuple
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline
import warnings
warnings.filterwarnings('ignore')

class SentimentAnalyzer:
    """
    Comprehensive sentiment analysis using multiple approaches:
    - VADER (lexicon-based)
    - TextBlob (rule-based)
    - Transformer models (deep learning)
    """
    
    def __init__(self, use_transformer: bool = True):
        self.logger = logging.getLogger(__name__)
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.use_transformer = use_transformer
        
        # Initialize transformer model if requested
        self.transformer_pipeline = None
        if use_transformer:
            try:
                self.transformer_pipeline = pipeline(
                    "sentiment-analysis",
                    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                    tokenizer="cardiffnlp/twitter-roberta-base-sentiment-latest",
                    return_all_scores=True
                )
                self.logger.info("Transformer model loaded successfully")
            except Exception as e:
                self.logger.warning(f"Failed to load transformer model: {e}")
                self.use_transformer = False
    
    def analyze_vader(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using VADER (Valence Aware Dictionary and sEntiment Reasoner)
        Returns scores for positive, negative, neutral, and compound sentiment
        """
        try:
            scores = self.vader_analyzer.polarity_scores(text)
            return {
                'positive': scores['pos'],
                'negative': scores['neg'],
                'neutral': scores['neu'],
                'compound': scores['compound']
            }
        except Exception as e:
            self.logger.error(f"VADER analysis failed: {e}")
            return {'positive': 0, 'negative': 0, 'neutral': 1, 'compound': 0}
    
    def analyze_textblob(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using TextBlob
        Returns polarity (-1 to 1) and subjectivity (0 to 1)
        """
        try:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            # Convert polarity to positive/negative/neutral format
            if polarity > 0.1:
                sentiment = 'positive'
            elif polarity < -0.1:
                sentiment = 'negative'
            else:
                sentiment = 'neutral'
                
            return {
                'polarity': polarity,
                'subjectivity': subjectivity,
                'sentiment': sentiment,
                'confidence': abs(polarity)
            }
        except Exception as e:
            self.logger.error(f"TextBlob analysis failed: {e}")
            return {'polarity': 0, 'subjectivity': 0, 'sentiment': 'neutral', 'confidence': 0}
    
    def analyze_transformer(self, text: str) -> Dict[str, Union[str, float]]:
        """
        Analyze sentiment using transformer model
        Returns label and confidence score
        """
        if not self.transformer_pipeline:
            return {'label': 'NEUTRAL', 'confidence': 0.5}
            
        try:
            # Truncate text if too long
            if len(text) > 512:
                text = text[:512]
                
            results = self.transformer_pipeline(text)[0]
            
            # Find the highest scoring sentiment
            best_result = max(results, key=lambda x: x['score'])
            
            # Map labels to consistent format
            label_mapping = {
                'LABEL_0': 'negative',
                'LABEL_1': 'neutral', 
                'LABEL_2': 'positive',
                'NEGATIVE': 'negative',
                'NEUTRAL': 'neutral',
                'POSITIVE': 'positive'
            }
            
            mapped_label = label_mapping.get(best_result['label'], best_result['label'].lower())
            
            return {
                'label': mapped_label,
                'confidence': best_result['score'],
                'all_scores': {result['label']: result['score'] for result in results}
            }
        except Exception as e:
            self.logger.error(f"Transformer analysis failed: {e}")
            return {'label': 'neutral', 'confidence': 0.5}
    
    def analyze_single_comment(self, text: str) -> Dict[str, Union[str, float, Dict]]:
        """
        Comprehensive analysis of a single comment using all available methods
        """
        if not text or len(text.strip()) < 3:
            return self._get_empty_result()
        
        # Clean text
        text = text.strip()
        
        results = {
            'text': text[:100] + "..." if len(text) > 100 else text,
            'length': len(text)
        }
        
        # VADER analysis
        vader_scores = self.analyze_vader(text)
        results['vader'] = vader_scores
        
        # TextBlob analysis
        textblob_scores = self.analyze_textblob(text)
        results['textblob'] = textblob_scores
        
        # Transformer analysis
        if self.use_transformer:
            transformer_scores = self.analyze_transformer(text)
            results['transformer'] = transformer_scores
        
        # Calculate ensemble sentiment
        ensemble_result = self._calculate_ensemble_sentiment(
            vader_scores, textblob_scores, 
            transformer_scores if self.use_transformer else None
        )
        results['ensemble'] = ensemble_result
        
        return results
    
    def analyze_batch(self, texts: List[str]) -> List[Dict]:
        """
        Analyze multiple comments in batch
        """
        results = []
        total = len(texts)
        
        self.logger.info(f"Starting batch analysis of {total} comments")
        
        for i, text in enumerate(texts):
            if i % 100 == 0:
                self.logger.info(f"Processed {i}/{total} comments")
            
            result = self.analyze_single_comment(text)
            result['id'] = i
            results.append(result)
        
        self.logger.info(f"Completed batch analysis of {total} comments")
        return results
    
    def get_overall_sentiment_stats(self, results: List[Dict]) -> Dict[str, Union[int, float, Dict]]:
        """
        Calculate overall sentiment statistics from batch results
        """
        if not results:
            return {}
        
        # Count sentiments by different methods
        vader_sentiments = []
        textblob_sentiments = []
        transformer_sentiments = []
        ensemble_sentiments = []
        
        for result in results:
            if 'vader' in result:
                # Classify VADER compound score
                compound = result['vader']['compound']
                if compound >= 0.05:
                    vader_sentiments.append('positive')
                elif compound <= -0.05:
                    vader_sentiments.append('negative')
                else:
                    vader_sentiments.append('neutral')
            
            if 'textblob' in result:
                textblob_sentiments.append(result['textblob']['sentiment'])
            
            if 'transformer' in result:
                transformer_sentiments.append(result['transformer']['label'])
            
            if 'ensemble' in result:
                ensemble_sentiments.append(result['ensemble']['sentiment'])
        
        stats = {
            'total_comments': len(results),
            'average_length': np.mean([r.get('length', 0) for r in results]),
            'sentiment_distribution': {}
        }
        
        # Calculate distributions
        for method, sentiments in [
            ('vader', vader_sentiments),
            ('textblob', textblob_sentiments),
            ('transformer', transformer_sentiments),
            ('ensemble', ensemble_sentiments)
        ]:
            if sentiments:
                unique, counts = np.unique(sentiments, return_counts=True)
                stats['sentiment_distribution'][method] = {
                    sentiment: {
                        'count': int(count),
                        'percentage': round(count / len(sentiments) * 100, 2)
                    }
                    for sentiment, count in zip(unique, counts)
                }
        
        return stats
    
    def _calculate_ensemble_sentiment(self, vader_scores: Dict, textblob_scores: Dict, 
                                    transformer_scores: Dict = None) -> Dict[str, Union[str, float]]:
        """
        Calculate ensemble sentiment using weighted voting
        """
        sentiments = []
        weights = []
        
        # VADER contribution
        vader_compound = vader_scores['compound']
        if vader_compound >= 0.05:
            sentiments.append('positive')
            weights.append(abs(vader_compound))
        elif vader_compound <= -0.05:
            sentiments.append('negative')
            weights.append(abs(vader_compound))
        else:
            sentiments.append('neutral')
            weights.append(0.1)  # Low weight for neutral
        
        # TextBlob contribution
        textblob_sentiment = textblob_scores['sentiment']
        textblob_confidence = textblob_scores['confidence']
        sentiments.append(textblob_sentiment)
        weights.append(textblob_confidence if textblob_confidence > 0 else 0.1)
        
        # Transformer contribution (if available)
        if transformer_scores:
            transformer_sentiment = transformer_scores['label']
            transformer_confidence = transformer_scores['confidence']
            sentiments.append(transformer_sentiment)
            weights.append(transformer_confidence)
        
        # Weighted voting
        sentiment_votes = {'positive': 0, 'negative': 0, 'neutral': 0}
        total_weight = sum(weights)
        
        for sentiment, weight in zip(sentiments, weights):
            sentiment_votes[sentiment] += weight / total_weight
        
        # Find winning sentiment
        final_sentiment = max(sentiment_votes.keys(), key=lambda k: sentiment_votes[k])
        confidence = sentiment_votes[final_sentiment]
        
        return {
            'sentiment': final_sentiment,
            'confidence': round(confidence, 3),
            'vote_distribution': {k: round(v, 3) for k, v in sentiment_votes.items()}
        }
    
    def _get_empty_result(self) -> Dict:
        """Return empty result structure for invalid inputs"""
        return {
            'text': '',
            'length': 0,
            'vader': {'positive': 0, 'negative': 0, 'neutral': 1, 'compound': 0},
            'textblob': {'polarity': 0, 'subjectivity': 0, 'sentiment': 'neutral', 'confidence': 0},
            'ensemble': {'sentiment': 'neutral', 'confidence': 0.5}
        }

# Convenience function for quick analysis
def analyze_comments(comments: List[str], use_transformer: bool = True) -> Tuple[List[Dict], Dict]:
    """
    Convenience function to analyze a list of comments
    
    Args:
        comments: List of comment strings
        use_transformer: Whether to use transformer model
    
    Returns:
        Tuple of (individual_results, overall_stats)
    """
    analyzer = SentimentAnalyzer(use_transformer=use_transformer)
    results = analyzer.analyze_batch(comments)
    stats = analyzer.get_overall_sentiment_stats(results)
    return results, stats