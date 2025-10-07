"""
Security and Privacy Module for eConsultation Analyzer
Handles data anonymization, access control, and security compliance
"""

import hashlib
import hmac
import logging
import re
import secrets
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import json
from pathlib import Path
from functools import wraps

# Encryption libraries
try:
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    import base64
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False
    logging.warning("Cryptography library not available. Encryption features disabled.")

class DataAnonymizer:
    """
    Anonymizes personally identifiable information in consultation comments
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # PII patterns
        self.pii_patterns = {
            'email': re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', re.IGNORECASE),
            'phone': re.compile(r'\b(?:\+?1[-.\s]?)?(?:\(?[0-9]{3}\)?[-.\s]?)?[0-9]{3}[-.\s]?[0-9]{4}\b'),
            'ssn': re.compile(r'\b\d{3}-\d{2}-\d{4}\b'),
            'credit_card': re.compile(r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b'),
            'ip_address': re.compile(r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b'),
            'postal_code': re.compile(r'\b\d{5}(?:-\d{4})?\b'),
            'name_like': re.compile(r'\b[A-Z][a-z]+ [A-Z][a-z]+\b')  # Simple name pattern
        }
        
        # Replacement tokens
        self.replacements = {
            'email': '[EMAIL_REDACTED]',
            'phone': '[PHONE_REDACTED]',
            'ssn': '[SSN_REDACTED]',
            'credit_card': '[CARD_REDACTED]',
            'ip_address': '[IP_REDACTED]',
            'postal_code': '[POSTAL_REDACTED]',
            'name_like': '[NAME_REDACTED]'
        }
        
        # Hash mapping for consistent anonymization
        self.hash_mapping = {}
    
    def anonymize_text(self, text: str, preserve_structure: bool = True) -> Dict[str, Any]:
        """
        Anonymize PII in text while preserving analysis capability
        
        Args:
            text: Input text to anonymize
            preserve_structure: Whether to preserve text structure for analysis
            
        Returns:
            Dictionary with anonymized text and detection metadata
        """
        if not text:
            return {'anonymized_text': text, 'pii_detected': {}, 'redaction_count': 0}
        
        anonymized = text
        pii_detected = {}
        total_redactions = 0
        
        for pii_type, pattern in self.pii_patterns.items():
            matches = pattern.findall(text)
            if matches:
                pii_detected[pii_type] = len(matches)
                total_redactions += len(matches)
                
                if preserve_structure:
                    # Replace with consistent hashed tokens
                    for match in matches:
                        if match not in self.hash_mapping:
                            hash_value = hashlib.sha256(match.encode()).hexdigest()[:8]
                            self.hash_mapping[match] = f"{self.replacements[pii_type]}_{hash_value}"
                        anonymized = anonymized.replace(match, self.hash_mapping[match])
                else:
                    # Simple replacement
                    anonymized = pattern.sub(self.replacements[pii_type], anonymized)
        
        return {
            'anonymized_text': anonymized,
            'pii_detected': pii_detected,
            'redaction_count': total_redactions
        }
    
    def anonymize_dataset(self, comments: List[str]) -> Dict[str, Any]:
        """Anonymize an entire dataset of comments"""
        anonymized_comments = []
        total_pii_stats = {}
        
        for comment in comments:
            result = self.anonymize_text(comment)
            anonymized_comments.append(result['anonymized_text'])
            
            # Aggregate PII statistics
            for pii_type, count in result['pii_detected'].items():
                total_pii_stats[pii_type] = total_pii_stats.get(pii_type, 0) + count
        
        return {
            'anonymized_comments': anonymized_comments,
            'pii_statistics': total_pii_stats,
            'total_comments_processed': len(comments),
            'anonymization_timestamp': datetime.now().isoformat()
        }

class AccessControl:
    """
    Role-based access control for the eConsultation system
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.sessions = {}
        self.users = {}
        
        # Default roles and permissions
        self.roles = {
            'admin': {
                'read_comments', 'write_comments', 'delete_comments',
                'run_analysis', 'view_analytics', 'manage_users',
                'export_data', 'access_raw_data'
            },
            'analyst': {
                'read_comments', 'run_analysis', 'view_analytics', 'export_data'
            },
            'viewer': {
                'read_comments', 'view_analytics'
            },
            'public': {
                'view_analytics'
            }
        }
    
    def hash_password(self, password: str, salt: Optional[bytes] = None) -> Tuple[bytes, bytes]:
        """Hash password with salt"""
        if salt is None:
            salt = secrets.token_bytes(32)
        
        pwdhash = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 100000)
        return pwdhash, salt
    
    def verify_password(self, password: str, hash_bytes: bytes, salt: bytes) -> bool:
        """Verify password against hash"""
        pwdhash, _ = self.hash_password(password, salt)
        return hmac.compare_digest(pwdhash, hash_bytes)
    
    def create_user(self, username: str, password: str, role: str) -> bool:
        """Create a new user"""
        if username in self.users:
            return False
        
        if role not in self.roles:
            return False
        
        pwdhash, salt = self.hash_password(password)
        
        self.users[username] = {
            'password_hash': pwdhash,
            'salt': salt,
            'role': role,
            'created_at': datetime.now(),
            'last_login': None,
            'active': True
        }
        
        self.logger.info(f"User {username} created with role {role}")
        return True
    
    def authenticate_user(self, username: str, password: str) -> Optional[str]:
        """Authenticate user and return session token"""
        if username not in self.users or not self.users[username]['active']:
            return None
        
        user = self.users[username]
        if not self.verify_password(password, user['password_hash'], user['salt']):
            return None
        
        # Create session
        session_token = secrets.token_urlsafe(32)
        self.sessions[session_token] = {
            'username': username,
            'role': user['role'],
            'created_at': datetime.now(),
            'last_accessed': datetime.now()
        }
        
        # Update last login
        self.users[username]['last_login'] = datetime.now()
        
        self.logger.info(f"User {username} authenticated successfully")
        return session_token
    
    def validate_session(self, session_token: str) -> Optional[Dict[str, Any]]:
        """Validate session token and return user info"""
        if session_token not in self.sessions:
            return None
        
        session = self.sessions[session_token]
        
        # Check if session is expired (24 hours)
        if datetime.now() - session['created_at'] > timedelta(hours=24):
            del self.sessions[session_token]
            return None
        
        # Update last accessed
        session['last_accessed'] = datetime.now()
        return session
    
    def has_permission(self, session_token: str, permission: str) -> bool:
        """Check if user has specific permission"""
        session = self.validate_session(session_token)
        if not session:
            return False
        
        user_role = session['role']
        return permission in self.roles.get(user_role, set())
    
    def require_permission(self, permission: str):
        """Decorator to require specific permission"""
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                # Extract session token from request (implementation dependent)
                session_token = kwargs.get('session_token') or getattr(args[0], 'session_token', None)
                
                if not self.has_permission(session_token, permission):
                    raise PermissionError(f"Permission '{permission}' required")
                
                return func(*args, **kwargs)
            return wrapper
        return decorator
    
    def logout(self, session_token: str) -> bool:
        """Logout user by invalidating session"""
        if session_token in self.sessions:
            username = self.sessions[session_token]['username']
            del self.sessions[session_token]
            self.logger.info(f"User {username} logged out")
            return True
        return False

class DataEncryption:
    """
    Handles encryption and decryption of sensitive data
    """
    
    def __init__(self, key: Optional[bytes] = None):
        if not CRYPTO_AVAILABLE:
            raise ImportError("Cryptography library required for encryption")
        
        self.logger = logging.getLogger(__name__)
        
        if key is None:
            key = Fernet.generate_key()
        
        self.cipher_suite = Fernet(key)
        self.key = key
    
    @classmethod
    def generate_key_from_password(cls, password: str, salt: Optional[bytes] = None):
        """Generate encryption key from password"""
        if salt is None:
            salt = secrets.token_bytes(16)
        
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000
        )
        key = base64.urlsafe_b64encode(kdf.derive(password.encode()))
        return cls(key), salt
    
    def encrypt_text(self, text: str) -> str:
        """Encrypt text and return base64 encoded result"""
        encrypted_bytes = self.cipher_suite.encrypt(text.encode('utf-8'))
        return base64.urlsafe_b64encode(encrypted_bytes).decode('utf-8')
    
    def decrypt_text(self, encrypted_text: str) -> str:
        """Decrypt base64 encoded encrypted text"""
        encrypted_bytes = base64.urlsafe_b64decode(encrypted_text.encode('utf-8'))
        decrypted_bytes = self.cipher_suite.decrypt(encrypted_bytes)
        return decrypted_bytes.decode('utf-8')
    
    def encrypt_file(self, file_path: Path, output_path: Optional[Path] = None) -> Path:
        """Encrypt a file"""
        if output_path is None:
            output_path = file_path.with_suffix(file_path.suffix + '.enc')
        
        with open(file_path, 'rb') as f:
            file_data = f.read()
        
        encrypted_data = self.cipher_suite.encrypt(file_data)
        
        with open(output_path, 'wb') as f:
            f.write(encrypted_data)
        
        self.logger.info(f"File encrypted: {file_path} -> {output_path}")
        return output_path
    
    def decrypt_file(self, encrypted_path: Path, output_path: Optional[Path] = None) -> Path:
        """Decrypt a file"""
        if output_path is None:
            output_path = encrypted_path.with_suffix('')
        
        with open(encrypted_path, 'rb') as f:
            encrypted_data = f.read()
        
        decrypted_data = self.cipher_suite.decrypt(encrypted_data)
        
        with open(output_path, 'wb') as f:
            f.write(decrypted_data)
        
        self.logger.info(f"File decrypted: {encrypted_path} -> {output_path}")
        return output_path

class ComplianceManager:
    """
    Manages compliance with data protection regulations (GDPR, etc.)
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.retention_policies = {}
        self.data_processing_log = []
    
    def set_retention_policy(self, data_type: str, retention_days: int):
        """Set data retention policy for a data type"""
        self.retention_policies[data_type] = {
            'retention_days': retention_days,
            'set_date': datetime.now()
        }
        self.logger.info(f"Retention policy set for {data_type}: {retention_days} days")
    
    def log_data_processing(self, action: str, data_type: str, user: str, 
                          purpose: str, legal_basis: str):
        """Log data processing activity for compliance"""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'action': action,
            'data_type': data_type,
            'user': user,
            'purpose': purpose,
            'legal_basis': legal_basis
        }
        
        self.data_processing_log.append(log_entry)
        self.logger.info(f"Data processing logged: {action} on {data_type} by {user}")
    
    def generate_processing_report(self, start_date: datetime, 
                                 end_date: datetime) -> Dict[str, Any]:
        """Generate data processing report for compliance"""
        relevant_logs = [
            log for log in self.data_processing_log
            if start_date <= datetime.fromisoformat(log['timestamp']) <= end_date
        ]
        
        # Aggregate by action type
        action_summary = {}
        for log in relevant_logs:
            action = log['action']
            action_summary[action] = action_summary.get(action, 0) + 1
        
        # Aggregate by data type
        data_type_summary = {}
        for log in relevant_logs:
            data_type = log['data_type']
            data_type_summary[data_type] = data_type_summary.get(data_type, 0) + 1
        
        return {
            'report_period': {
                'start': start_date.isoformat(),
                'end': end_date.isoformat()
            },
            'total_activities': len(relevant_logs),
            'action_summary': action_summary,
            'data_type_summary': data_type_summary,
            'detailed_logs': relevant_logs,
            'retention_policies': self.retention_policies
        }
    
    def identify_expired_data(self) -> List[Dict[str, Any]]:
        """Identify data that has exceeded retention period"""
        expired_data = []
        current_date = datetime.now()
        
        for log in self.data_processing_log:
            if log['action'] == 'create':
                data_type = log['data_type']
                if data_type in self.retention_policies:
                    retention_days = self.retention_policies[data_type]['retention_days']
                    log_date = datetime.fromisoformat(log['timestamp'])
                    
                    if (current_date - log_date).days > retention_days:
                        expired_data.append({
                            'log_entry': log,
                            'days_expired': (current_date - log_date).days - retention_days
                        })
        
        return expired_data

class SecurityAudit:
    """
    Security audit and monitoring functionality
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.audit_log = []
        self.security_events = []
    
    def log_security_event(self, event_type: str, severity: str, 
                          description: str, user: Optional[str] = None,
                          ip_address: Optional[str] = None):
        """Log security-related events"""
        event = {
            'timestamp': datetime.now().isoformat(),
            'event_type': event_type,
            'severity': severity,
            'description': description,
            'user': user,
            'ip_address': ip_address
        }
        
        self.security_events.append(event)
        self.logger.warning(f"Security event: {event_type} - {description}")
    
    def detect_suspicious_activity(self, session_logs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Detect potentially suspicious user activity"""
        suspicious_activities = []
        
        # Group by user
        user_activities = {}
        for log in session_logs:
            user = log.get('username', 'unknown')
            if user not in user_activities:
                user_activities[user] = []
            user_activities[user].append(log)
        
        for user, activities in user_activities.items():
            # Check for rapid login attempts
            login_times = [
                datetime.fromisoformat(act['timestamp']) 
                for act in activities if act.get('action') == 'login'
            ]
            
            if len(login_times) > 10:  # More than 10 logins
                recent_logins = [
                    t for t in login_times 
                    if (datetime.now() - t) < timedelta(hours=1)
                ]
                
                if len(recent_logins) > 5:
                    suspicious_activities.append({
                        'user': user,
                        'type': 'rapid_login_attempts',
                        'severity': 'medium',
                        'details': f"{len(recent_logins)} logins in the last hour"
                    })
            
            # Check for unusual access patterns
            access_times = [
                datetime.fromisoformat(act['timestamp']).hour
                for act in activities
            ]
            
            if access_times:
                unusual_hours = [h for h in access_times if h < 6 or h > 22]  # Outside business hours
                if len(unusual_hours) > len(access_times) * 0.5:  # More than 50% unusual
                    suspicious_activities.append({
                        'user': user,
                        'type': 'unusual_access_hours',
                        'severity': 'low',
                        'details': f"Frequent access outside business hours"
                    })
        
        return suspicious_activities
    
    def generate_security_report(self) -> Dict[str, Any]:
        """Generate comprehensive security report"""
        recent_events = [
            event for event in self.security_events
            if (datetime.now() - datetime.fromisoformat(event['timestamp'])) < timedelta(days=30)
        ]
        
        # Count by severity
        severity_counts = {}
        for event in recent_events:
            severity = event['severity']
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
        
        # Count by event type
        type_counts = {}
        for event in recent_events:
            event_type = event['event_type']
            type_counts[event_type] = type_counts.get(event_type, 0) + 1
        
        return {
            'report_generated': datetime.now().isoformat(),
            'report_period_days': 30,
            'total_security_events': len(recent_events),
            'events_by_severity': severity_counts,
            'events_by_type': type_counts,
            'high_severity_events': [e for e in recent_events if e['severity'] == 'high'],
            'recommendations': self._generate_security_recommendations(recent_events)
        }
    
    def _generate_security_recommendations(self, events: List[Dict[str, Any]]) -> List[str]:
        """Generate security recommendations based on events"""
        recommendations = []
        
        high_severity_count = sum(1 for e in events if e['severity'] == 'high')
        if high_severity_count > 0:
            recommendations.append("Review and address all high-severity security events immediately")
        
        login_failures = sum(1 for e in events if e['event_type'] == 'login_failure')
        if login_failures > 10:
            recommendations.append("Consider implementing account lockout policies for repeated login failures")
        
        if len(events) > 100:
            recommendations.append("High volume of security events detected - consider enhanced monitoring")
        
        return recommendations

# Global instances
data_anonymizer = DataAnonymizer()
access_control = AccessControl()
compliance_manager = ComplianceManager()
security_audit = SecurityAudit()

# Decorator for secure endpoints
def require_authentication(permission: str = None):
    """Decorator to require authentication and optional permission"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            session_token = kwargs.get('session_token')
            
            if not session_token:
                raise PermissionError("Authentication required")
            
            session = access_control.validate_session(session_token)
            if not session:
                raise PermissionError("Invalid or expired session")
            
            if permission and not access_control.has_permission(session_token, permission):
                raise PermissionError(f"Permission '{permission}' required")
            
            # Add user info to kwargs
            kwargs['user_info'] = session
            
            return func(*args, **kwargs)
        return wrapper
    return decorator