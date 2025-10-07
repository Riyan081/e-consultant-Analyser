"""
AI Chat Assistant for eConsultation Platform
Provides real-time Q&A and guidance using consultation data
"""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import json
import re

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForQuestionAnswering
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("Transformers not available for AI assistant")

class ConsultationChatbot:
    """
    AI-powered chatbot that can answer questions about consultation documents
    and provide guidance on the consultation process
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.conversation_history = []
        self.consultation_context = ""
        self.qa_pipeline = None
        
        # Initialize Q&A model if available
        if TRANSFORMERS_AVAILABLE:
            try:
                self.qa_pipeline = pipeline(
                    "question-answering",
                    model="distilbert-base-cased-distilled-squad",
                    tokenizer="distilbert-base-cased-distilled-squad"
                )
                self.logger.info("AI Assistant initialized successfully")
            except Exception as e:
                self.logger.warning(f"Could not load Q&A model: {e}")
        
        # Predefined responses for common questions
        self.predefined_responses = {
            "how to submit": "To submit your feedback, please upload a file containing your comments or use the text input form. Supported formats include CSV, JSON, Excel, and plain text files.",
            "deadline": "Please check the consultation document for specific submission deadlines. Typically, consultation periods run for 30-60 days.",
            "anonymous": "Yes, you can submit anonymous feedback. Your identity will be kept confidential and only aggregate analysis will be shared publicly.",
            "format": "You can submit feedback in multiple formats: structured (CSV/Excel with comment, category, stakeholder columns) or unstructured (plain text, one comment per line).",
            "categories": "Common categories include: Compliance, Financial Impact, Technical Implementation, Legal Framework, Timeline, and General Feedback.",
            "analysis": "Our AI system analyzes sentiment (positive/negative/neutral), generates summaries, creates word clouds, and identifies key themes in the feedback.",
            "results": "Analysis results include sentiment distribution, key themes, stakeholder insights, word clouds, and comprehensive reports that help policymakers understand public opinion.",
            "help": "I can help you with: submitting feedback, understanding the analysis, explaining consultation categories, and providing guidance on the consultation process."
        }
    
    def set_consultation_context(self, document_text: str, title: str = ""):
        """Set the consultation document context for Q&A"""
        self.consultation_context = document_text
        self.consultation_title = title
        self.logger.info(f"Consultation context set: {title}")
    
    def get_response(self, user_message: str, user_id: str = "anonymous", analysis_results: Dict = None) -> Dict[str, Any]:
        """Generate response to user message with optional analysis context"""
        user_message_lower = user_message.lower().strip()
        
        # Log conversation
        self.conversation_history.append({
            'timestamp': datetime.now().isoformat(),
            'user_id': user_id,
            'message': user_message,
            'type': 'user'
        })
        
        response = self._generate_response(user_message_lower, analysis_results)
        
        # Log bot response
        self.conversation_history.append({
            'timestamp': datetime.now().isoformat(),
            'user_id': 'assistant',
            'message': response['message'],
            'type': 'bot',
            'confidence': response.get('confidence', 0.5)
        })
        
        return response
    
    def _generate_response(self, user_message: str, analysis_results: Dict = None) -> Dict[str, Any]:
        """Internal method to generate response with analysis context"""
        
        # Check for analysis-specific questions first
        if analysis_results and self._is_analysis_query(user_message):
            return self._generate_analysis_insights(user_message, analysis_results)
        
        # Check for predefined responses
        for key, response in self.predefined_responses.items():
            if key in user_message:
                return {
                    'message': response,
                    'type': 'predefined',
                    'confidence': 0.9,
                    'suggestions': self._get_follow_up_suggestions(key)
                }
        
        # Try Q&A with consultation document
        if self.qa_pipeline and self.consultation_context and "?" in user_message:
            try:
                result = self.qa_pipeline(
                    question=user_message,
                    context=self.consultation_context[:2000]  # Limit context length
                )
                
                if result['score'] > 0.3:  # Confidence threshold
                    return {
                        'message': result['answer'],
                        'type': 'qa_extraction',
                        'confidence': result['score'],
                        'source': 'consultation_document'
                    }
            except Exception as e:
                self.logger.warning(f"Q&A pipeline failed: {e}")
        
        # Fallback to intent-based responses
        intent = self._classify_intent(user_message)
        return self._handle_intent(intent, user_message)
    
    def _classify_intent(self, message: str) -> str:
        """Classify user intent from message"""
        intents = {
            'greeting': ['hello', 'hi', 'hey', 'good morning', 'good afternoon'],
            'help': ['help', 'assist', 'guide', 'support'],
            'submission': ['submit', 'upload', 'send', 'file'],
            'analysis': ['analyze', 'sentiment', 'summary', 'results'],
            'process': ['process', 'how does', 'workflow', 'steps'],
            'technical': ['error', 'not working', 'bug', 'issue'],
            'goodbye': ['bye', 'goodbye', 'thank you', 'thanks']
        }
        
        for intent, keywords in intents.items():
            if any(keyword in message for keyword in keywords):
                return intent
        
        return 'general'
    
    def _handle_intent(self, intent: str, message: str) -> Dict[str, Any]:
        """Handle specific user intents"""
        responses = {
            'greeting': {
                'message': "Hello! I'm your eConsultation Assistant. I can help you submit feedback, understand the analysis process, or answer questions about the consultation. How can I assist you today?",
                'suggestions': ["How to submit feedback?", "What analysis is performed?", "What file formats are supported?"]
            },
            'help': {
                'message': "I can help you with:\n• Submitting consultation feedback\n• Understanding analysis results\n• File format requirements\n• Consultation process guidance\n\nWhat specific help do you need?",
                'suggestions': ["Submission process", "Analysis explanation", "File formats"]
            },
            'submission': {
                'message': "To submit feedback:\n1. Prepare your comments (CSV, Excel, JSON, or text)\n2. Use the file upload feature\n3. Review the preview\n4. Click 'Start Analysis'\n\nNeed help with file formatting?",
                'suggestions': ["File format help", "Example data", "Upload issues"]
            },
            'analysis': {
                'message': "Our AI analysis provides:\n• Sentiment Analysis (positive/negative/neutral)\n• Text Summarization (key themes)\n• Word Clouds (visual insights)\n• Category Classification\n• Stakeholder Insights\n\nWhich aspect interests you most?",
                'suggestions': ["Sentiment analysis", "Word clouds", "Summaries"]
            },
            'process': {
                'message': "The consultation process:\n1. Document published for feedback\n2. Stakeholders submit comments\n3. AI analysis identifies patterns\n4. Reports generated for policymakers\n5. Results inform decision-making\n\nWant to know more about any step?",
                'suggestions': ["Analysis methods", "Report generation", "Timeline"]
            },
            'technical': {
                'message': "If you're experiencing technical issues:\n• Check file format compatibility\n• Ensure file size is under 200MB\n• Try refreshing the page\n• Contact support if problems persist\n\nWhat specific issue are you facing?",
                'suggestions': ["File upload error", "Analysis not working", "Browser issues"]
            },
            'goodbye': {
                'message': "Thank you for using the eConsultation platform! Your feedback helps improve governance and policy-making. Feel free to ask if you need more help.",
                'suggestions': []
            },
            'general': {
                'message': "I'm here to help with the consultation process. You can ask me about submitting feedback, understanding analysis results, or general guidance. What would you like to know?",
                'suggestions': ["How to submit?", "Analysis features", "Get help"]
            }
        }
        
        response = responses.get(intent, responses['general'])
        response['type'] = 'intent_based'
        response['confidence'] = 0.7
        
        return response
    
    def _get_follow_up_suggestions(self, key: str) -> List[str]:
        """Get contextual follow-up suggestions"""
        suggestions_map = {
            'submit': ["File format examples", "Upload troubleshooting", "Submission confirmation"],
            'analysis': ["View sample results", "Understanding sentiment scores", "Download reports"],
            'format': ["CSV template download", "Excel format guide", "JSON structure"],
            'help': ["Submission guide", "Analysis overview", "Technical support"]
        }
        return suggestions_map.get(key, ["How can I help further?"])
    
    def get_consultation_stats(self) -> Dict[str, Any]:
        """Get statistics about the consultation"""
        return {
            'total_interactions': len(self.conversation_history),
            'unique_users': len(set(c['user_id'] for c in self.conversation_history if c['type'] == 'user')),
            'common_questions': self._get_common_questions(),
            'last_updated': datetime.now().isoformat()
        }
    
    def _get_common_questions(self) -> List[Dict[str, Any]]:
        """Analyze common question patterns"""
        user_messages = [c['message'] for c in self.conversation_history if c['type'] == 'user']
        
        # Simple keyword frequency
        keywords = {}
        for message in user_messages:
            words = message.lower().split()
            for word in words:
                if len(word) > 3:  # Skip short words
                    keywords[word] = keywords.get(word, 0) + 1
        
        # Get top keywords
        top_keywords = sorted(keywords.items(), key=lambda x: x[1], reverse=True)[:10]
        
        return [{'keyword': k, 'frequency': v} for k, v in top_keywords]
    
    def _is_analysis_query(self, message: str) -> bool:
        """Check if the message is asking about analysis results"""
        analysis_keywords = [
            'sentiment', 'results', 'insights', 'findings', 'analysis', 'summary',
            'positive', 'negative', 'neutral', 'comments', 'feedback', 'themes',
            'categories', 'statistics', 'trends', 'patterns', 'recommendations'
        ]
        return any(keyword in message for keyword in analysis_keywords)
    
    def _generate_analysis_insights(self, message: str, analysis_results: Dict) -> Dict[str, Any]:
        """Generate insights based on analysis results"""
        try:
            # Extract key insights from analysis results
            insights = []
            
            # Sentiment insights
            if 'sentiment_analysis' in analysis_results:
                sentiment_stats = analysis_results['sentiment_analysis']['overall_statistics']
                if 'sentiment_distribution' in sentiment_stats:
                    ensemble_dist = sentiment_stats['sentiment_distribution'].get('ensemble', {})
                    if ensemble_dist:
                        pos_pct = ensemble_dist.get('positive', {}).get('percentage', 0)
                        neg_pct = ensemble_dist.get('negative', {}).get('percentage', 0)
                        neu_pct = ensemble_dist.get('neutral', {}).get('percentage', 0)
                        
                        insights.append(f"📊 **Sentiment Analysis:** {pos_pct:.1f}% positive, {neg_pct:.1f}% negative, {neu_pct:.1f}% neutral")
                        
                        if pos_pct > 60:
                            insights.append("✅ **Key Finding:** Overall positive reception with strong stakeholder support")
                        elif neg_pct > 50:
                            insights.append("⚠️ **Key Finding:** Significant concerns raised - review negative feedback themes")
                        else:
                            insights.append("⚖️ **Key Finding:** Mixed reception - balanced stakeholder views")
            
            # Summary insights
            if 'summarization' in analysis_results:
                summary_data = analysis_results['summarization']['overall_summary']
                if summary_data.get('key_themes'):
                    top_themes = summary_data['key_themes'][:3]
                    theme_names = [theme['theme'] for theme in top_themes]
                    insights.append(f"🔍 **Top Themes:** {', '.join(theme_names)}")
                
                if summary_data.get('most_common_concerns'):
                    concerns = summary_data['most_common_concerns'][:2]
                    insights.append(f"⚠️ **Main Concerns:** {'; '.join(concerns)}")
            
            # Category insights
            if 'category_analysis' in analysis_results:
                categories = list(analysis_results['category_analysis'].keys())
                if categories:
                    insights.append(f"📂 **Categories Found:** {len(categories)} - {', '.join(categories[:3])}{'...' if len(categories) > 3 else ''}")
            
            # Recommendations
            if 'insights_and_recommendations' in analysis_results:
                recommendations = analysis_results['insights_and_recommendations'].get('recommendations', [])
                if recommendations:
                    insights.append(f"💡 **Top Recommendation:** {recommendations[0]}")
            
            # Basic stats
            total_comments = analysis_results.get('total_comments', 0)
            insights.insert(0, f"📈 **Analysis Overview:** {total_comments} comments analyzed")
            
            if insights:
                response_message = "\n\n".join(insights)
                response_message += "\n\n**Need more details?** Ask about specific aspects like 'sentiment breakdown', 'key themes', or 'recommendations'."
            else:
                response_message = "I can see analysis results are available, but I need more specific information to provide insights. What would you like to know about the analysis?"
            
            return {
                'message': response_message,
                'type': 'analysis_insights',
                'confidence': 0.8,
                'suggestions': ["Sentiment breakdown", "Key themes", "Recommendations", "Category analysis"]
            }
        
        except Exception as e:
            self.logger.error(f"Error generating analysis insights: {e}")
            return {
                'message': "I'm having trouble accessing the analysis results right now. Please try asking about specific aspects like sentiment or themes.",
                'type': 'error',
                'confidence': 0.3
            }
    
    def export_conversation(self, user_id: str = None) -> List[Dict[str, Any]]:
        """Export conversation history"""
        if user_id:
            return [c for c in self.conversation_history if c['user_id'] == user_id]
        return self.conversation_history

# Global chatbot instance
consultation_chatbot = ConsultationChatbot()
