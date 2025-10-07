"""
Multi-Language Support for eConsultation Analyzer
Provides automatic language detection and translation capabilities
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter
import json
from pathlib import Path

# Language detection
try:
    from langdetect import detect, detect_langs, DetectorFactory
    from langdetect.lang_detect_exception import LangDetectException
    LANGDETECT_AVAILABLE = True
    # Set seed for consistent results
    DetectorFactory.seed = 0
except ImportError:
    LANGDETECT_AVAILABLE = False
    logging.warning("langdetect not available. Language detection disabled.")

# Translation (optional)
try:
    from googletrans import Translator
    GOOGLETRANS_AVAILABLE = True
except ImportError:
    GOOGLETRANS_AVAILABLE = False
    logging.warning("googletrans not available. Translation features limited.")

class LanguageAnalyzer:
    """
    Multi-language support for eConsultation analysis
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Language mapping
        self.language_names = {
            'en': 'English',
            'es': 'Spanish',
            'fr': 'French',
            'de': 'German',
            'it': 'Italian',
            'pt': 'Portuguese',
            'nl': 'Dutch',
            'pl': 'Polish',
            'ru': 'Russian',
            'zh': 'Chinese',
            'ja': 'Japanese',
            'ko': 'Korean',
            'ar': 'Arabic',
            'hi': 'Hindi',
            'th': 'Thai',
            'vi': 'Vietnamese',
            'tr': 'Turkish',
            'sv': 'Swedish',
            'no': 'Norwegian',
            'da': 'Danish',
            'fi': 'Finnish'
        }
        
        # Initialize translator if available
        self.translator = None
        if GOOGLETRANS_AVAILABLE:
            try:
                self.translator = Translator()
            except Exception as e:
                self.logger.warning(f"Could not initialize translator: {e}")
        
        # Load stopwords for different languages
        self.stopwords = self._load_multilingual_stopwords()
    
    def detect_language(self, text: str) -> Dict[str, Any]:
        """
        Detect the language of a text
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with detected language information
        """
        if not LANGDETECT_AVAILABLE:
            return {
                'language': 'en',  # Default to English
                'language_name': 'English',
                'confidence': 0.5,
                'method': 'default'
            }
        
        try:
            # Clean text for better detection
            clean_text = text.strip()
            if len(clean_text) < 10:  # Too short for reliable detection
                return {
                    'language': 'en',
                    'language_name': 'English',
                    'confidence': 0.3,
                    'method': 'default_short_text'
                }
            
            # Detect language with confidence scores
            detections = detect_langs(clean_text)
            
            if detections:
                primary_detection = detections[0]
                lang_code = primary_detection.lang
                confidence = primary_detection.prob
                
                return {
                    'language': lang_code,
                    'language_name': self.language_names.get(lang_code, lang_code),
                    'confidence': confidence,
                    'method': 'langdetect',
                    'alternatives': [
                        {
                            'language': det.lang,
                            'language_name': self.language_names.get(det.lang, det.lang),
                            'confidence': det.prob
                        }
                        for det in detections[1:3]  # Top 3 alternatives
                    ]
                }
            else:
                return {
                    'language': 'en',
                    'language_name': 'English',
                    'confidence': 0.3,
                    'method': 'fallback'
                }
                
        except LangDetectException as e:
            self.logger.warning(f"Language detection failed: {e}")
            return {
                'language': 'en',
                'language_name': 'English',
                'confidence': 0.2,
                'method': 'error_fallback',
                'error': str(e)
            }
    
    def analyze_language_distribution(self, texts: List[str]) -> Dict[str, Any]:
        """
        Analyze language distribution across multiple texts
        
        Args:
            texts: List of text strings
            
        Returns:
            Language distribution analysis
        """
        language_counts = Counter()
        total_texts = len(texts)
        detection_results = []
        
        for i, text in enumerate(texts):
            if not text or not text.strip():
                continue
                
            detection = self.detect_language(text)
            detection_results.append({
                'index': i,
                'text_preview': text[:100] + '...' if len(text) > 100 else text,
                'detection': detection
            })
            
            language_counts[detection['language']] += 1
        
        # Calculate percentages
        language_stats = {}
        for lang, count in language_counts.items():
            percentage = (count / total_texts) * 100
            language_stats[lang] = {
                'language_name': self.language_names.get(lang, lang),
                'count': count,
                'percentage': percentage
            }
        
        # Identify primary language
        primary_lang = language_counts.most_common(1)[0][0] if language_counts else 'en'
        
        return {
            'total_texts': total_texts,
            'texts_analyzed': len(detection_results),
            'primary_language': primary_lang,
            'primary_language_name': self.language_names.get(primary_lang, primary_lang),
            'language_distribution': language_stats,
            'multilingual': len(language_counts) > 1,
            'detection_details': detection_results[:10]  # First 10 for inspection
        }
    
    def translate_text(self, text: str, target_language: str = 'en', 
                      source_language: str = 'auto') -> Dict[str, Any]:
        """
        Translate text to target language
        
        Args:
            text: Text to translate
            target_language: Target language code
            source_language: Source language code ('auto' for detection)
            
        Returns:
            Translation result
        """
        if not self.translator:
            return {
                'error': 'Translation service not available',
                'original_text': text,
                'target_language': target_language
            }
        
        try:
            if len(text.strip()) < 3:
                return {
                    'translated_text': text,
                    'original_text': text,
                    'source_language': source_language,
                    'target_language': target_language,
                    'confidence': 0.5,
                    'method': 'no_translation_needed'
                }
            
            result = self.translator.translate(
                text, 
                src=source_language, 
                dest=target_language
            )
            
            return {
                'translated_text': result.text,
                'original_text': text,
                'source_language': result.src,
                'target_language': target_language,
                'confidence': 0.8,  # Google Translate is generally reliable
                'method': 'google_translate',
                'detected_source_language_name': self.language_names.get(result.src, result.src)
            }
            
        except Exception as e:
            self.logger.error(f"Translation failed: {e}")
            return {
                'error': str(e),
                'original_text': text,
                'target_language': target_language,
                'method': 'translation_error'
            }
    
    def translate_batch(self, texts: List[str], target_language: str = 'en',
                       source_language: str = 'auto', max_batch_size: int = 50) -> List[Dict[str, Any]]:
        """
        Translate multiple texts
        
        Args:
            texts: List of texts to translate
            target_language: Target language code
            source_language: Source language code
            max_batch_size: Maximum texts per batch
            
        Returns:
            List of translation results
        """
        results = []
        
        # Process in batches to avoid API limits
        for i in range(0, len(texts), max_batch_size):
            batch = texts[i:i + max_batch_size]
            
            for text in batch:
                translation = self.translate_text(text, target_language, source_language)
                results.append(translation)
        
        return results
    
    def create_multilingual_summary(self, texts: List[str]) -> Dict[str, Any]:
        """
        Create a summary that handles multiple languages
        
        Args:
            texts: List of comments in potentially different languages
            
        Returns:
            Multilingual analysis summary
        """
        # Analyze language distribution
        lang_analysis = self.analyze_language_distribution(texts)
        
        # Separate texts by language
        texts_by_language = {}
        english_texts = []
        
        for i, text in enumerate(texts):
            if not text or not text.strip():
                continue
                
            detection = self.detect_language(text)
            lang = detection['language']
            
            if lang not in texts_by_language:
                texts_by_language[lang] = []
            texts_by_language[lang].append({
                'index': i,
                'text': text,
                'detection': detection
            })
            
            # If English or high-confidence English, add to English texts
            if lang == 'en' or (lang in ['es', 'fr', 'de'] and detection['confidence'] > 0.8):
                english_texts.append(text)
            elif self.translator:  # Translate to English for analysis
                translation = self.translate_text(text, 'en')
                if 'translated_text' in translation:
                    english_texts.append(translation['translated_text'])
        
        # Generate insights
        insights = []
        
        if lang_analysis['multilingual']:
            insights.append(f"The consultation received feedback in {len(lang_analysis['language_distribution'])} different languages, indicating international engagement.")
            
            # Top languages
            sorted_langs = sorted(
                lang_analysis['language_distribution'].items(),
                key=lambda x: x[1]['count'],
                reverse=True
            )
            
            top_3_langs = sorted_langs[:3]
            lang_names = [self.language_names.get(lang, lang) for lang, _ in top_3_langs]
            insights.append(f"Primary languages: {', '.join(lang_names)}")
        
        # Language-specific analysis
        language_summaries = {}
        for lang, texts_info in texts_by_language.items():
            if len(texts_info) >= 3:  # Only analyze if enough samples
                lang_texts = [info['text'] for info in texts_info]
                
                # Basic statistics
                avg_length = sum(len(text) for text in lang_texts) / len(lang_texts)
                
                language_summaries[lang] = {
                    'language_name': self.language_names.get(lang, lang),
                    'comment_count': len(lang_texts),
                    'average_length': avg_length,
                    'sample_comments': lang_texts[:3]  # First 3 as samples
                }
        
        return {
            'language_analysis': lang_analysis,
            'english_texts_available': len(english_texts),
            'language_summaries': language_summaries,
            'multilingual_insights': insights,
            'translation_needed': lang_analysis['primary_language'] != 'en',
            'recommendation': self._get_multilingual_recommendation(lang_analysis)
        }
    
    def preprocess_multilingual_text(self, text: str, language: str = None) -> str:
        """
        Preprocess text considering its language
        
        Args:
            text: Input text
            language: Language code (auto-detect if None)
            
        Returns:
            Preprocessed text
        """
        if not text or not text.strip():
            return ""
        
        # Detect language if not provided
        if not language:
            detection = self.detect_language(text)
            language = detection['language']
        
        # Basic cleaning (universal)
        import re
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S*@\S*\s?', '', text)
        
        # Language-specific preprocessing
        if language in ['zh', 'ja', 'ko']:  # CJK languages
            # Don't convert to lowercase for CJK
            pass
        else:
            text = text.lower()
        
        # Remove language-specific stopwords if available
        if language in self.stopwords:
            words = text.split()
            filtered_words = [word for word in words if word not in self.stopwords[language]]
            text = ' '.join(filtered_words)
        
        return text.strip()
    
    def _load_multilingual_stopwords(self) -> Dict[str, set]:
        """Load stopwords for different languages"""
        # Basic stopwords for common languages
        stopwords = {
            'en': {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'this', 'that', 'these', 'those'},
            'es': {'el', 'la', 'de', 'que', 'y', 'a', 'en', 'un', 'es', 'se', 'no', 'te', 'lo', 'le', 'da', 'su', 'por', 'son', 'con', 'para', 'del', 'las', 'los', 'una', 'como', 'pero', 'sus', 'está', 'han', 'todo'},
            'fr': {'le', 'de', 'et', 'à', 'un', 'il', 'être', 'et', 'en', 'avoir', 'que', 'pour', 'dans', 'ce', 'son', 'une', 'sur', 'avec', 'ne', 'se', 'pas', 'tout', 'plus', 'par', 'grand', 'comme', 'cette', 'leur', 'bien'},
            'de': {'der', 'die', 'und', 'in', 'den', 'von', 'zu', 'das', 'mit', 'sich', 'des', 'auf', 'für', 'ist', 'im', 'dem', 'nicht', 'ein', 'eine', 'als', 'auch', 'es', 'an', 'werden', 'aus', 'er', 'hat', 'dass', 'sie', 'nach'},
            'pt': {'o', 'a', 'de', 'e', 'do', 'da', 'em', 'um', 'para', 'é', 'com', 'não', 'uma', 'os', 'no', 'se', 'na', 'por', 'mais', 'as', 'dos', 'como', 'mas', 'foi', 'ao', 'ele', 'das', 'tem', 'à', 'seu'},
            'it': {'il', 'di', 'che', 'e', 'la', 'per', 'un', 'in', 'con', 'del', 'da', 'a', 'al', 'le', 'si', 'dei', 'è', 'nel', 'una', 'come', 'su', 'non', 'lo', 'gli', 'sono', 'ma', 'alla', 'più', 'delle', 'lui'}
        }
        
        return stopwords
    
    def _get_multilingual_recommendation(self, lang_analysis: Dict[str, Any]) -> str:
        """Get recommendation based on language analysis"""
        primary_lang = lang_analysis['primary_language']
        multilingual = lang_analysis['multilingual']
        
        if not multilingual:
            if primary_lang == 'en':
                return "Single-language consultation (English). Standard analysis methods can be applied."
            else:
                lang_name = self.language_names.get(primary_lang, primary_lang)
                return f"Single-language consultation ({lang_name}). Consider translating to English for more comprehensive analysis, or use language-specific NLP models."
        else:
            lang_count = len(lang_analysis['language_distribution'])
            return f"Multilingual consultation with {lang_count} languages detected. Recommend: 1) Translate all comments to English for unified analysis, 2) Provide language-specific summaries, 3) Consider cultural context in interpretation."

# Global language analyzer instance
language_analyzer = LanguageAnalyzer()