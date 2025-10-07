"""
Advanced Analytics Module for eConsultation Analyzer
Provides machine learning-powered insights including clustering, topic modeling, and trends
"""

import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
from collections import Counter, defaultdict
import json

# ML and NLP libraries
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.decomposition import LatentDirichletAllocation, NMF
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    import umap
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logging.warning("Scikit-learn not available. Advanced analytics disabled.")

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    logging.warning("NetworkX not available. Network analysis disabled.")

class AdvancedAnalyzer:
    """
    Advanced analytics engine for eConsultation data
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        if not SKLEARN_AVAILABLE:
            self.logger.warning("Advanced analytics features limited without scikit-learn")
    
    def perform_topic_modeling(self, texts: List[str], n_topics: int = 5, 
                             method: str = 'lda') -> Dict[str, Any]:
        """
        Perform topic modeling to discover hidden themes in comments
        
        Args:
            texts: List of comment texts
            n_topics: Number of topics to discover
            method: 'lda' (Latent Dirichlet Allocation) or 'nmf' (Non-negative Matrix Factorization)
        """
        if not SKLEARN_AVAILABLE or not texts:
            return {"error": "Topic modeling not available"}
        
        try:
            # Preprocess texts
            vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                min_df=2,
                max_df=0.8,
                ngram_range=(1, 2)
            )
            
            doc_term_matrix = vectorizer.fit_transform(texts)
            feature_names = vectorizer.get_feature_names_out()
            
            # Choose model
            if method.lower() == 'lda':
                model = LatentDirichletAllocation(
                    n_components=n_topics,
                    random_state=42,
                    max_iter=10,
                    learning_method='online'
                )
            else:  # NMF
                model = NMF(
                    n_components=n_topics,
                    random_state=42,
                    alpha=0.1,
                    l1_ratio=0.5
                )
            
            model.fit(doc_term_matrix)
            
            # Extract topics
            topics = []
            for topic_idx, topic in enumerate(model.components_):
                top_words_idx = topic.argsort()[-10:][::-1]
                top_words = [feature_names[i] for i in top_words_idx]
                word_weights = [topic[i] for i in top_words_idx]
                
                topics.append({
                    'id': topic_idx,
                    'words': list(zip(top_words, word_weights)),
                    'dominant_words': top_words[:5]
                })
            
            # Assign documents to topics
            doc_topic_probs = model.transform(doc_term_matrix)
            dominant_topics = np.argmax(doc_topic_probs, axis=1)
            
            # Calculate topic coherence (simplified)
            topic_coherence = []
            for i, topic in enumerate(topics):
                coherence = sum(weight for _, weight in topic['words'][:5])
                topic_coherence.append(coherence)
            
            return {
                'method': method,
                'n_topics': n_topics,
                'topics': topics,
                'document_topics': dominant_topics.tolist(),
                'document_topic_probabilities': doc_topic_probs.tolist(),
                'topic_coherence': topic_coherence,
                'model_perplexity': getattr(model, 'perplexity', lambda x: None)(doc_term_matrix)
            }
            
        except Exception as e:
            self.logger.error(f"Topic modeling failed: {e}")
            return {"error": str(e)}
    
    def perform_comment_clustering(self, texts: List[str], method: str = 'kmeans', 
                                 n_clusters: Optional[int] = None) -> Dict[str, Any]:
        """
        Cluster similar comments together
        
        Args:
            texts: List of comment texts
            method: 'kmeans', 'dbscan', or 'auto'
            n_clusters: Number of clusters (for kmeans)
        """
        if not SKLEARN_AVAILABLE or not texts:
            return {"error": "Clustering not available"}
        
        try:
            # Vectorize texts
            vectorizer = TfidfVectorizer(
                max_features=500,
                stop_words='english',
                min_df=2,
                max_df=0.8
            )
            
            X = vectorizer.fit_transform(texts)
            
            # Choose clustering method
            if method == 'auto' or n_clusters is None:
                # Use DBSCAN for automatic cluster detection
                eps_values = np.arange(0.1, 1.0, 0.1)
                best_score = -1
                best_eps = 0.5
                
                for eps in eps_values:
                    clusterer = DBSCAN(eps=eps, min_samples=3, metric='cosine')
                    cluster_labels = clusterer.fit_predict(X.toarray())
                    
                    n_clusters_found = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
                    
                    if n_clusters_found > 1:
                        try:
                            score = silhouette_score(X.toarray(), cluster_labels, metric='cosine')
                            if score > best_score:
                                best_score = score
                                best_eps = eps
                        except:
                            continue
                
                # Final clustering with best parameters
                clusterer = DBSCAN(eps=best_eps, min_samples=3, metric='cosine')
                cluster_labels = clusterer.fit_predict(X.toarray())
                
            elif method == 'dbscan':
                clusterer = DBSCAN(eps=0.5, min_samples=3, metric='cosine')
                cluster_labels = clusterer.fit_predict(X.toarray())
                
            else:  # kmeans
                if n_clusters is None:
                    # Find optimal number of clusters using elbow method
                    inertias = []
                    K_range = range(2, min(11, len(texts)//2))
                    
                    for k in K_range:
                        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                        kmeans.fit(X)
                        inertias.append(kmeans.inertia_)
                    
                    # Simple elbow detection
                    diffs = np.diff(inertias)
                    n_clusters = K_range[np.argmax(diffs)] if diffs.size > 0 else 3
                
                clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                cluster_labels = clusterer.fit_predict(X)
            
            # Analyze clusters
            unique_labels = set(cluster_labels)
            n_clusters_found = len(unique_labels) - (1 if -1 in unique_labels else 0)
            
            clusters = {}
            feature_names = vectorizer.get_feature_names_out()
            
            for cluster_id in unique_labels:
                if cluster_id == -1:  # Noise points in DBSCAN
                    continue
                
                cluster_mask = cluster_labels == cluster_id
                cluster_texts = [texts[i] for i in range(len(texts)) if cluster_mask[i]]
                
                # Get representative terms for cluster
                if hasattr(clusterer, 'cluster_centers_'):
                    # For KMeans
                    center = clusterer.cluster_centers_[cluster_id]
                    top_terms_idx = center.argsort()[-10:][::-1]
                    top_terms = [feature_names[i] for i in top_terms_idx]
                else:
                    # For DBSCAN, compute centroid manually
                    cluster_vectors = X[cluster_mask]
                    if cluster_vectors.shape[0] > 0:
                        centroid = np.mean(cluster_vectors.toarray(), axis=0)
                        top_terms_idx = centroid.argsort()[-10:][::-1]
                        top_terms = [feature_names[i] for i in top_terms_idx]
                    else:
                        top_terms = []
                
                clusters[int(cluster_id)] = {
                    'size': len(cluster_texts),
                    'representative_terms': top_terms,
                    'sample_comments': cluster_texts[:3],  # First 3 as examples
                    'percentage': len(cluster_texts) / len(texts) * 100
                }
            
            # Calculate silhouette score if possible
            silhouette = None
            if n_clusters_found > 1 and len(set(cluster_labels)) > 1:
                try:
                    silhouette = silhouette_score(X.toarray(), cluster_labels, metric='cosine')
                except:
                    pass
            
            return {
                'method': method,
                'n_clusters': n_clusters_found,
                'cluster_labels': cluster_labels.tolist(),
                'clusters': clusters,
                'silhouette_score': silhouette,
                'noise_points': sum(1 for label in cluster_labels if label == -1)
            }
            
        except Exception as e:
            self.logger.error(f"Clustering failed: {e}")
            return {"error": str(e)}
    
    def analyze_temporal_trends(self, comments_data: List[Dict[str, Any]], 
                              time_column: str = 'timestamp') -> Dict[str, Any]:
        """
        Analyze trends over time in comment sentiment and topics
        
        Args:
            comments_data: List of comment dictionaries with timestamps
            time_column: Name of the timestamp column
        """
        try:
            df = pd.DataFrame(comments_data)
            
            if time_column not in df.columns or df.empty:
                return {"error": "No valid timestamp data found"}
            
            # Convert timestamps
            df[time_column] = pd.to_datetime(df[time_column], errors='coerce')
            df = df.dropna(subset=[time_column])
            
            if df.empty:
                return {"error": "No valid timestamps after conversion"}
            
            # Resample by day
            df.set_index(time_column, inplace=True)
            
            # Daily comment counts
            daily_counts = df.resample('D').size()
            
            # Sentiment trends (if available)
            sentiment_trends = {}
            if 'sentiment' in df.columns:
                sentiment_daily = df.groupby([df.index.date, 'sentiment']).size().unstack(fill_value=0)
                sentiment_trends = {
                    'daily_sentiment': sentiment_daily.to_dict(),
                    'sentiment_percentages': (sentiment_daily.div(sentiment_daily.sum(axis=1), axis=0) * 100).to_dict()
                }
            
            # Category trends (if available)
            category_trends = {}
            if 'category' in df.columns:
                category_daily = df.groupby([df.index.date, 'category']).size().unstack(fill_value=0)
                category_trends = {
                    'daily_categories': category_daily.to_dict(),
                    'category_percentages': (category_daily.div(category_daily.sum(axis=1), axis=0) * 100).to_dict()
                }
            
            # Detect anomalies in comment volume
            rolling_mean = daily_counts.rolling(window=7, center=True).mean()
            rolling_std = daily_counts.rolling(window=7, center=True).std()
            
            anomalies = []
            threshold = 2  # Standard deviations
            
            for date, count in daily_counts.items():
                if pd.notna(rolling_mean.loc[date]) and pd.notna(rolling_std.loc[date]):
                    if abs(count - rolling_mean.loc[date]) > threshold * rolling_std.loc[date]:
                        anomalies.append({
                            'date': date.isoformat(),
                            'count': int(count),
                            'expected': float(rolling_mean.loc[date]),
                            'deviation': float(abs(count - rolling_mean.loc[date]) / rolling_std.loc[date])
                        })
            
            return {
                'date_range': {
                    'start': df.index.min().isoformat(),
                    'end': df.index.max().isoformat(),
                    'total_days': len(daily_counts)
                },
                'daily_counts': daily_counts.to_dict(),
                'sentiment_trends': sentiment_trends,
                'category_trends': category_trends,
                'anomalies': anomalies,
                'summary_stats': {
                    'avg_daily_comments': float(daily_counts.mean()),
                    'max_daily_comments': int(daily_counts.max()),
                    'min_daily_comments': int(daily_counts.min()),
                    'total_comments': len(df)
                }
            }
            
        except Exception as e:
            self.logger.error(f"Temporal trend analysis failed: {e}")
            return {"error": str(e)}
    
    def generate_stakeholder_network(self, comments_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate stakeholder interaction network based on comment similarity
        """
        if not NETWORKX_AVAILABLE:
            return {"error": "Network analysis not available (NetworkX required)"}
        
        try:
            # Group comments by stakeholder
            stakeholder_comments = defaultdict(list)
            for comment in comments_data:
                stakeholder = comment.get('stakeholder', 'Unknown')
                if stakeholder and stakeholder != 'Unknown':
                    stakeholder_comments[stakeholder].append(comment.get('comment', ''))
            
            if len(stakeholder_comments) < 2:
                return {"error": "Insufficient stakeholders for network analysis"}
            
            # Create similarity matrix between stakeholders
            if SKLEARN_AVAILABLE:
                stakeholders = list(stakeholder_comments.keys())
                stakeholder_texts = [' '.join(texts) for texts in stakeholder_comments.values()]
                
                vectorizer = TfidfVectorizer(stop_words='english', max_features=200)
                tfidf_matrix = vectorizer.fit_transform(stakeholder_texts)
                
                # Calculate cosine similarity
                similarity_matrix = (tfidf_matrix * tfidf_matrix.T).toarray()
                
                # Create network
                G = nx.Graph()
                
                # Add nodes
                for stakeholder in stakeholders:
                    G.add_node(stakeholder, 
                             comment_count=len(stakeholder_comments[stakeholder]),
                             avg_comment_length=np.mean([len(c) for c in stakeholder_comments[stakeholder]]))
                
                # Add edges for similar stakeholders
                threshold = 0.1  # Minimum similarity threshold
                for i, stakeholder1 in enumerate(stakeholders):
                    for j, stakeholder2 in enumerate(stakeholders[i+1:], i+1):
                        similarity = similarity_matrix[i][j]
                        if similarity > threshold:
                            G.add_edge(stakeholder1, stakeholder2, weight=similarity)
                
                # Calculate network metrics
                centrality = nx.degree_centrality(G)
                betweenness = nx.betweenness_centrality(G)
                clustering = nx.clustering(G)
                
                # Identify communities
                try:
                    communities = list(nx.community.greedy_modularity_communities(G))
                    community_info = []
                    for i, community in enumerate(communities):
                        community_info.append({
                            'id': i,
                            'members': list(community),
                            'size': len(community)
                        })
                except:
                    community_info = []
                
                return {
                    'network_stats': {
                        'nodes': G.number_of_nodes(),
                        'edges': G.number_of_edges(),
                        'density': nx.density(G),
                        'average_clustering': nx.average_clustering(G)
                    },
                    'centrality_measures': {
                        'degree_centrality': centrality,
                        'betweenness_centrality': betweenness,
                        'clustering_coefficient': clustering
                    },
                    'communities': community_info,
                    'top_connected_stakeholders': sorted(centrality.items(), 
                                                       key=lambda x: x[1], reverse=True)[:5]
                }
            
        except Exception as e:
            self.logger.error(f"Network analysis failed: {e}")
            return {"error": str(e)}
    
    def detect_comment_quality_issues(self, texts: List[str]) -> Dict[str, Any]:
        """
        Detect potential quality issues in comments (spam, duplicates, etc.)
        """
        try:
            issues = {
                'duplicates': [],
                'very_short': [],
                'very_long': [],
                'potential_spam': [],
                'low_quality': []
            }
            
            # Text similarity for duplicate detection
            if SKLEARN_AVAILABLE and len(texts) > 1:
                vectorizer = TfidfVectorizer(stop_words='english', max_features=100)
                try:
                    tfidf_matrix = vectorizer.fit_transform(texts)
                    similarity_matrix = (tfidf_matrix * tfidf_matrix.T).toarray()
                    
                    # Find duplicates (high similarity)
                    duplicate_threshold = 0.8
                    for i in range(len(texts)):
                        for j in range(i+1, len(texts)):
                            if similarity_matrix[i][j] > duplicate_threshold:
                                issues['duplicates'].append({
                                    'index1': i,
                                    'index2': j,
                                    'similarity': float(similarity_matrix[i][j]),
                                    'text1_preview': texts[i][:100],
                                    'text2_preview': texts[j][:100]
                                })
                except:
                    pass
            
            # Length-based issues
            word_counts = [len(text.split()) for text in texts]
            char_counts = [len(text) for text in texts]
            
            avg_words = np.mean(word_counts)
            avg_chars = np.mean(char_counts)
            
            for i, text in enumerate(texts):
                words = len(text.split())
                chars = len(text)
                
                # Very short comments
                if words < 3 or chars < 20:
                    issues['very_short'].append({
                        'index': i,
                        'word_count': words,
                        'char_count': chars,
                        'text_preview': text[:50]
                    })
                
                # Very long comments
                elif words > avg_words * 3 or chars > avg_chars * 3:
                    issues['very_long'].append({
                        'index': i,
                        'word_count': words,
                        'char_count': chars,
                        'text_preview': text[:100]
                    })
                
                # Potential spam indicators
                spam_indicators = [
                    text.count('!') > 5,  # Excessive exclamation
                    text.count('?') > 3,  # Too many questions
                    len(set(text.lower().split())) / len(text.split()) < 0.5 if len(text.split()) > 10 else False,  # Low lexical diversity
                    any(char * 3 in text for char in 'abcdefghijklmnopqrstuvwxyz'),  # Repeated characters
                ]
                
                if sum(spam_indicators) >= 2:
                    issues['potential_spam'].append({
                        'index': i,
                        'indicators': spam_indicators,
                        'text_preview': text[:100]
                    })
            
            return {
                'total_comments': len(texts),
                'issues_found': {k: len(v) for k, v in issues.items()},
                'issues_detail': issues,
                'quality_score': max(0, 100 - sum(len(v) for v in issues.values()) / len(texts) * 100)
            }
            
        except Exception as e:
            self.logger.error(f"Quality detection failed: {e}")
            return {"error": str(e)}
    
    def generate_comprehensive_insights(self, comments_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate comprehensive advanced insights combining all analysis methods
        """
        insights = {
            'timestamp': datetime.now().isoformat(),
            'total_comments_analyzed': len(comments_data)
        }
        
        texts = [c.get('comment', '') for c in comments_data if c.get('comment')]
        
        if not texts:
            return {"error": "No valid comments found"}
        
        # Topic modeling
        self.logger.info("Performing topic modeling...")
        insights['topic_analysis'] = self.perform_topic_modeling(texts, n_topics=5)
        
        # Comment clustering  
        self.logger.info("Performing comment clustering...")
        insights['clustering_analysis'] = self.perform_comment_clustering(texts)
        
        # Temporal trends
        self.logger.info("Analyzing temporal trends...")
        insights['temporal_trends'] = self.analyze_temporal_trends(comments_data)
        
        # Stakeholder network
        self.logger.info("Building stakeholder network...")
        insights['stakeholder_network'] = self.generate_stakeholder_network(comments_data)
        
        # Quality analysis
        self.logger.info("Detecting quality issues...")
        insights['quality_analysis'] = self.detect_comment_quality_issues(texts)
        
        return insights

# Global analyzer instance
advanced_analyzer = AdvancedAnalyzer()