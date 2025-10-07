"""
Database Models and Management for eConsultation Analyzer
Provides persistent storage for analysis results, user management, and audit trails
"""

import logging
from typing import List, Dict, Optional, Any
from datetime import datetime
from pathlib import Path
import json

try:
    from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text, Float, Boolean, ForeignKey
    from sqlalchemy.ext.declarative import declarative_base
    from sqlalchemy.orm import sessionmaker, relationship, Session
    from sqlalchemy.dialects.postgresql import JSONB
    from sqlalchemy.sql import func
    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False
    logging.warning("SQLAlchemy not available. Database features disabled.")

if SQLALCHEMY_AVAILABLE:
    Base = declarative_base()

    class ConsultationSession(Base):
        """Represents a consultation session/document"""
        __tablename__ = 'consultation_sessions'
        
        id = Column(Integer, primary_key=True)
        title = Column(String(500), nullable=False)
        description = Column(Text)
        document_url = Column(String(1000))
        start_date = Column(DateTime)
        end_date = Column(DateTime)
        status = Column(String(50), default='active')  # active, closed, archived
        created_at = Column(DateTime, default=func.now())
        updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
        
        # Relationships
        comments = relationship("Comment", back_populates="session")
        analyses = relationship("Analysis", back_populates="session")

    class Stakeholder(Base):
        """Represents a stakeholder/commenter"""
        __tablename__ = 'stakeholders'
        
        id = Column(Integer, primary_key=True)
        name = Column(String(200))
        email = Column(String(200))
        organization = Column(String(300))
        stakeholder_type = Column(String(100))  # individual, organization, government, etc.
        verified = Column(Boolean, default=False)
        created_at = Column(DateTime, default=func.now())
        
        # Relationships
        comments = relationship("Comment", back_populates="stakeholder")

    class Comment(Base):
        """Represents a single comment/feedback"""
        __tablename__ = 'comments'
        
        id = Column(Integer, primary_key=True)
        session_id = Column(Integer, ForeignKey('consultation_sessions.id'))
        stakeholder_id = Column(Integer, ForeignKey('stakeholders.id'), nullable=True)
        
        content = Column(Text, nullable=False)
        category = Column(String(100))
        section_reference = Column(String(200))  # Which section of document
        priority = Column(Integer, default=0)
        word_count = Column(Integer)
        
        # Sentiment analysis results
        sentiment_positive = Column(Float)
        sentiment_negative = Column(Float)
        sentiment_neutral = Column(Float)
        sentiment_compound = Column(Float)
        sentiment_final = Column(String(20))
        sentiment_confidence = Column(Float)
        
        # Metadata
        submitted_at = Column(DateTime, default=func.now())
        processed_at = Column(DateTime)
        ip_address = Column(String(45))  # For audit
        user_agent = Column(Text)
        
        # Relationships
        session = relationship("ConsultationSession", back_populates="comments")
        stakeholder = relationship("Stakeholder", back_populates="comments")

    class Analysis(Base):
        """Represents a complete analysis run"""
        __tablename__ = 'analyses'
        
        id = Column(Integer, primary_key=True)
        session_id = Column(Integer, ForeignKey('consultation_sessions.id'))
        
        analysis_type = Column(String(100))  # full, sentiment_only, etc.
        total_comments = Column(Integer)
        processing_time_seconds = Column(Float)
        
        # Analysis results (stored as JSON)
        sentiment_distribution = Column(Text)  # JSON
        key_themes = Column(Text)  # JSON
        summary = Column(Text)
        insights = Column(Text)  # JSON
        
        # Configuration used
        config_used = Column(Text)  # JSON
        model_versions = Column(Text)  # JSON
        
        # Metadata
        created_at = Column(DateTime, default=func.now())
        created_by = Column(String(100))
        
        # Relationships
        session = relationship("ConsultationSession", back_populates="analyses")

    class AuditLog(Base):
        """Audit trail for all system actions"""
        __tablename__ = 'audit_logs'
        
        id = Column(Integer, primary_key=True)
        action = Column(String(100), nullable=False)
        resource_type = Column(String(50))  # comment, analysis, session
        resource_id = Column(Integer)
        user_id = Column(String(100))
        ip_address = Column(String(45))
        details = Column(Text)  # JSON
        timestamp = Column(DateTime, default=func.now())

class DatabaseManager:
    """Database management and operations"""
    
    def __init__(self, database_url: str = "sqlite:///econsultation.db"):
        if not SQLALCHEMY_AVAILABLE:
            raise ImportError("SQLAlchemy required for database functionality")
        
        self.engine = create_engine(database_url, echo=False)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.logger = logging.getLogger(__name__)
        
        # Create tables
        Base.metadata.create_all(bind=self.engine)
        self.logger.info("Database initialized")
    
    def get_session(self) -> Session:
        """Get database session"""
        return self.SessionLocal()
    
    def create_consultation_session(self, title: str, description: str = None, 
                                  start_date: datetime = None, end_date: datetime = None) -> int:
        """Create a new consultation session"""
        with self.get_session() as db:
            session = ConsultationSession(
                title=title,
                description=description,
                start_date=start_date or datetime.now(),
                end_date=end_date
            )
            db.add(session)
            db.commit()
            db.refresh(session)
            
            self.log_action("create_session", "session", session.id, details={"title": title})
            return session.id
    
    def store_comments(self, session_id: int, comments_data: List[Dict[str, Any]]) -> List[int]:
        """Store multiple comments in database"""
        comment_ids = []
        
        with self.get_session() as db:
            for comment_data in comments_data:
                # Find or create stakeholder
                stakeholder_id = None
                if comment_data.get('stakeholder'):
                    stakeholder_id = self._find_or_create_stakeholder(
                        db, comment_data['stakeholder'], comment_data.get('email')
                    )
                
                comment = Comment(
                    session_id=session_id,
                    stakeholder_id=stakeholder_id,
                    content=comment_data['comment'],
                    category=comment_data.get('category'),
                    word_count=len(comment_data['comment'].split()),
                    submitted_at=comment_data.get('timestamp', datetime.now())
                )
                
                db.add(comment)
                db.flush()  # Get ID without committing
                comment_ids.append(comment.id)
            
            db.commit()
            self.log_action("store_comments", "comment", None, 
                          details={"session_id": session_id, "count": len(comments_data)})
        
        return comment_ids
    
    def update_sentiment_analysis(self, comment_id: int, sentiment_results: Dict[str, Any]) -> None:
        """Update comment with sentiment analysis results"""
        with self.get_session() as db:
            comment = db.query(Comment).filter(Comment.id == comment_id).first()
            if comment:
                ensemble = sentiment_results.get('ensemble', {})
                vader = sentiment_results.get('vader', {})
                
                comment.sentiment_positive = vader.get('positive', 0)
                comment.sentiment_negative = vader.get('negative', 0)
                comment.sentiment_neutral = vader.get('neutral', 0)
                comment.sentiment_compound = vader.get('compound', 0)
                comment.sentiment_final = ensemble.get('sentiment', 'neutral')
                comment.sentiment_confidence = ensemble.get('confidence', 0)
                comment.processed_at = datetime.now()
                
                db.commit()
    
    def store_analysis_results(self, session_id: int, analysis_results: Dict[str, Any], 
                             config: Dict[str, Any]) -> int:
        """Store complete analysis results"""
        with self.get_session() as db:
            analysis = Analysis(
                session_id=session_id,
                analysis_type='full',
                total_comments=analysis_results.get('total_comments', 0),
                sentiment_distribution=json.dumps(analysis_results.get('sentiment_analysis', {}).get('overall_statistics', {})),
                key_themes=json.dumps(analysis_results.get('summarization', {}).get('overall_summary', {}).get('key_themes', [])),
                summary=analysis_results.get('summarization', {}).get('overall_summary', {}).get('overall_summary', ''),
                insights=json.dumps(analysis_results.get('insights_and_recommendations', {})),
                config_used=json.dumps(config)
            )
            
            db.add(analysis)
            db.commit()
            db.refresh(analysis)
            
            self.log_action("store_analysis", "analysis", analysis.id, 
                          details={"session_id": session_id})
            return analysis.id
    
    def get_session_analytics(self, session_id: int) -> Dict[str, Any]:
        """Get comprehensive analytics for a session"""
        with self.get_session() as db:
            session = db.query(ConsultationSession).filter(ConsultationSession.id == session_id).first()
            if not session:
                return {}
            
            # Comment statistics
            comments = db.query(Comment).filter(Comment.session_id == session_id).all()
            
            # Sentiment distribution
            sentiment_counts = {'positive': 0, 'negative': 0, 'neutral': 0}
            for comment in comments:
                if comment.sentiment_final:
                    sentiment_counts[comment.sentiment_final] = sentiment_counts.get(comment.sentiment_final, 0) + 1
            
            # Category distribution
            category_counts = {}
            for comment in comments:
                if comment.category:
                    category_counts[comment.category] = category_counts.get(comment.category, 0) + 1
            
            # Stakeholder stats
            unique_stakeholders = db.query(Stakeholder.id).join(Comment).filter(Comment.session_id == session_id).distinct().count()
            
            return {
                'session_info': {
                    'id': session.id,
                    'title': session.title,
                    'status': session.status,
                    'start_date': session.start_date,
                    'end_date': session.end_date
                },
                'comment_stats': {
                    'total_comments': len(comments),
                    'avg_word_count': sum(c.word_count or 0 for c in comments) / len(comments) if comments else 0,
                    'sentiment_distribution': sentiment_counts,
                    'category_distribution': category_counts
                },
                'stakeholder_stats': {
                    'unique_stakeholders': unique_stakeholders
                },
                'recent_analyses': self._get_recent_analyses(db, session_id)
            }
    
    def search_comments(self, session_id: int, query: str, sentiment: str = None, 
                       category: str = None, limit: int = 100) -> List[Dict[str, Any]]:
        """Search comments with filters"""
        with self.get_session() as db:
            filters = [Comment.session_id == session_id]
            
            if query:
                filters.append(Comment.content.ilike(f"%{query}%"))
            
            if sentiment:
                filters.append(Comment.sentiment_final == sentiment)
            
            if category:
                filters.append(Comment.category == category)
            
            comments = db.query(Comment).filter(*filters).limit(limit).all()
            
            return [{
                'id': c.id,
                'content': c.content[:200] + "..." if len(c.content) > 200 else c.content,
                'category': c.category,
                'sentiment': c.sentiment_final,
                'confidence': c.sentiment_confidence,
                'submitted_at': c.submitted_at,
                'word_count': c.word_count
            } for c in comments]
    
    def _find_or_create_stakeholder(self, db: Session, name: str, email: str = None) -> int:
        """Find existing stakeholder or create new one"""
        stakeholder = None
        
        if email:
            stakeholder = db.query(Stakeholder).filter(Stakeholder.email == email).first()
        
        if not stakeholder and name:
            stakeholder = db.query(Stakeholder).filter(Stakeholder.name == name).first()
        
        if not stakeholder:
            stakeholder = Stakeholder(name=name, email=email)
            db.add(stakeholder)
            db.flush()
        
        return stakeholder.id
    
    def _get_recent_analyses(self, db: Session, session_id: int, limit: int = 5) -> List[Dict[str, Any]]:
        """Get recent analyses for a session"""
        analyses = db.query(Analysis).filter(Analysis.session_id == session_id)\
                     .order_by(Analysis.created_at.desc()).limit(limit).all()
        
        return [{
            'id': a.id,
            'analysis_type': a.analysis_type,
            'total_comments': a.total_comments,
            'created_at': a.created_at,
            'processing_time': a.processing_time_seconds
        } for a in analyses]
    
    def log_action(self, action: str, resource_type: str, resource_id: int = None, 
                   user_id: str = None, details: Dict[str, Any] = None) -> None:
        """Log system action for audit trail"""
        try:
            with self.get_session() as db:
                log_entry = AuditLog(
                    action=action,
                    resource_type=resource_type,
                    resource_id=resource_id,
                    user_id=user_id,
                    details=json.dumps(details) if details else None
                )
                db.add(log_entry)
                db.commit()
        except Exception as e:
            self.logger.error(f"Failed to log action: {e}")

# Global database manager
db_manager = None

def init_database(database_url: str = "sqlite:///econsultation.db") -> DatabaseManager:
    """Initialize database manager"""
    global db_manager
    if SQLALCHEMY_AVAILABLE:
        db_manager = DatabaseManager(database_url)
        return db_manager
    else:
        logging.warning("Database not available")
        return None

def get_db_manager() -> Optional[DatabaseManager]:
    """Get global database manager"""
    return db_manager