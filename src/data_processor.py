"""
Data Processing Module for eConsultation Analyzer
Handles data loading, cleaning, preprocessing, and validation
"""

import logging
import re
import json
from typing import List, Dict, Union, Optional, Tuple, Any
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
import csv
import openpyxl
from io import StringIO

class DataProcessor:
    """
    Comprehensive data processing pipeline for eConsultation comments:
    - Load data from various formats (CSV, JSON, Excel, TXT)
    - Clean and validate comment data
    - Handle encoding and formatting issues
    - Extract metadata and categorize comments
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Supported file formats
        self.supported_formats = {'.csv', '.json', '.xlsx', '.xls', '.txt'}
        
        # Common column name mappings for different data sources
        self.column_mappings = {
            'comment': ['comment', 'comments', 'feedback', 'suggestion', 'text', 'content', 'message'],
            'id': ['id', 'comment_id', 'feedback_id', 'serial_no', 'sr_no', 'number'],
            'timestamp': ['timestamp', 'date', 'created_at', 'submitted_on', 'time'],
            'category': ['category', 'section', 'provision', 'topic', 'type'],
            'stakeholder': ['stakeholder', 'user', 'submitter', 'name', 'organization'],
            'email': ['email', 'email_address', 'contact'],
            'rating': ['rating', 'score', 'priority', 'importance']
        }
    
    def detect_file_format(self, file_path: Union[str, Path]) -> str:
        """Detect file format from extension"""
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix in self.supported_formats:
            return suffix
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Supported: {self.supported_formats}")
    
    def load_csv_data(self, file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load data from CSV file with error handling"""
        try:
            # Try different encodings
            encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            
            for encoding in encodings:
                try:
                    df = pd.read_csv(file_path, encoding=encoding, **kwargs)
                    self.logger.info(f"Successfully loaded CSV with {encoding} encoding")
                    return df
                except UnicodeDecodeError:
                    continue
            
            # If all encodings fail, try with error handling
            df = pd.read_csv(file_path, encoding='utf-8', errors='replace', **kwargs)
            self.logger.warning("Loaded CSV with character replacement due to encoding issues")
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading CSV file: {e}")
            raise
    
    def load_json_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """Load data from JSON file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Handle different JSON structures
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                if 'data' in data:
                    df = pd.DataFrame(data['data'])
                elif 'comments' in data:
                    df = pd.DataFrame(data['comments'])
                else:
                    # Try to create DataFrame from dictionary values
                    df = pd.DataFrame([data])
            else:
                raise ValueError("Unsupported JSON structure")
            
            self.logger.info(f"Successfully loaded JSON file with {len(df)} records")
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading JSON file: {e}")
            raise
    
    def load_excel_data(self, file_path: Union[str, Path], sheet_name: Optional[str] = None) -> pd.DataFrame:
        """Load data from Excel file"""
        try:
            # Try to read Excel file
            df = pd.read_excel(file_path, sheet_name=sheet_name)
            self.logger.info(f"Successfully loaded Excel file with {len(df)} records")
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading Excel file: {e}")
            raise
    
    def load_text_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """Load data from plain text file (one comment per line)"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # Clean lines and remove empty ones
            comments = [line.strip() for line in lines if line.strip()]
            
            # Create DataFrame
            df = pd.DataFrame({
                'id': range(1, len(comments) + 1),
                'comment': comments
            })
            
            self.logger.info(f"Successfully loaded text file with {len(df)} comments")
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading text file: {e}")
            raise
    
    def load_data(self, file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """
        Load data from file automatically detecting format
        
        Args:
            file_path: Path to the data file
            **kwargs: Additional arguments for pandas read functions
            
        Returns:
            pandas DataFrame with loaded data
        """
        file_format = self.detect_file_format(file_path)
        
        if file_format == '.csv':
            return self.load_csv_data(file_path, **kwargs)
        elif file_format == '.json':
            return self.load_json_data(file_path)
        elif file_format in ['.xlsx', '.xls']:
            return self.load_excel_data(file_path, **kwargs)
        elif file_format == '.txt':
            return self.load_text_data(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")
    
    def normalize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize column names to standard format"""
        df_normalized = df.copy()
        
        # Convert all column names to lowercase and replace spaces/special chars
        df_normalized.columns = [
            re.sub(r'[^\w]', '_', col.lower().strip()) 
            for col in df_normalized.columns
        ]
        
        # Map to standard column names
        column_map = {}
        for standard_name, variations in self.column_mappings.items():
            for col in df_normalized.columns:
                if any(variation in col for variation in variations):
                    column_map[col] = standard_name
                    break
        
        df_normalized = df_normalized.rename(columns=column_map)
        
        # If no comment column found, try to identify the main text column
        if 'comment' not in df_normalized.columns:
            text_columns = [col for col in df_normalized.columns 
                          if df_normalized[col].dtype == 'object' and 
                          df_normalized[col].str.len().mean() > 50]  # Likely to be text
            
            if text_columns:
                df_normalized = df_normalized.rename(columns={text_columns[0]: 'comment'})
                self.logger.info(f"Identified '{text_columns[0]}' as comment column")
        
        return df_normalized
    
    def clean_text(self, text: str) -> str:
        """Clean individual text entries"""
        if pd.isna(text) or not isinstance(text, str):
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Remove control characters
        text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x84\x86-\x9f]', '', text)
        
        # Remove HTML tags if present
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs (keep for reference but clean for analysis)
        # text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '[URL]', text)
        
        # Remove email addresses
        # text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)
        
        # Remove excessive punctuation
        text = re.sub(r'[.]{3,}', '...', text)
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[?]{2,}', '?', text)
        
        return text.strip()
    
    def validate_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Validate and clean the loaded data
        
        Args:
            df: Input DataFrame
            
        Returns:
            Tuple of (cleaned DataFrame, validation report)
        """
        validation_report = {
            'original_rows': len(df),
            'original_columns': len(df.columns),
            'issues_found': [],
            'cleaning_actions': []
        }
        
        # Ensure we have a comment column
        if 'comment' not in df.columns:
            validation_report['issues_found'].append("No comment column found")
            raise ValueError("No comment column identified in the data")
        
        # Clean text data
        original_null_count = df['comment'].isna().sum()
        df['comment'] = df['comment'].fillna("").apply(self.clean_text)
        
        if original_null_count > 0:
            validation_report['cleaning_actions'].append(
                f"Filled {original_null_count} null comments with empty strings"
            )
        
        # Remove completely empty comments
        empty_comments = df['comment'].str.len() == 0
        if empty_comments.any():
            df = df[~empty_comments].reset_index(drop=True)
            validation_report['cleaning_actions'].append(
                f"Removed {empty_comments.sum()} empty comments"
            )
        
        # Remove very short comments (likely not meaningful)
        short_comments = df['comment'].str.len() < 10
        if short_comments.any():
            df = df[~short_comments].reset_index(drop=True)
            validation_report['cleaning_actions'].append(
                f"Removed {short_comments.sum()} very short comments (< 10 characters)"
            )
        
        # Add ID column if missing
        if 'id' not in df.columns:
            df['id'] = range(1, len(df) + 1)
            validation_report['cleaning_actions'].append("Added ID column")
        
        # Parse timestamps if available
        if 'timestamp' in df.columns:
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
                invalid_timestamps = df['timestamp'].isna().sum()
                if invalid_timestamps > 0:
                    validation_report['issues_found'].append(
                        f"{invalid_timestamps} invalid timestamps"
                    )
            except Exception as e:
                validation_report['issues_found'].append(f"Could not parse timestamps: {e}")
        
        # Detect duplicate comments
        duplicates = df['comment'].duplicated()
        if duplicates.any():
            validation_report['issues_found'].append(
                f"{duplicates.sum()} duplicate comments found"
            )
        
        validation_report['final_rows'] = len(df)
        validation_report['final_columns'] = len(df.columns)
        
        self.logger.info(f"Data validation completed: {validation_report['original_rows']} -> {validation_report['final_rows']} rows")
        
        return df, validation_report
    
    def categorize_comments(self, df: pd.DataFrame, 
                          category_keywords: Optional[Dict[str, List[str]]] = None) -> pd.DataFrame:
        """
        Automatically categorize comments based on keywords
        
        Args:
            df: DataFrame with comments
            category_keywords: Dictionary mapping categories to keyword lists
            
        Returns:
            DataFrame with added category column
        """
        if category_keywords is None:
            # Default eConsultation categories
            category_keywords = {
                'compliance': ['compliance', 'regulation', 'regulatory', 'mandatory', 'requirement'],
                'financial': ['financial', 'cost', 'fee', 'expense', 'budget', 'funding'],
                'procedure': ['procedure', 'process', 'step', 'method', 'approach'],
                'timeline': ['timeline', 'deadline', 'time', 'period', 'duration'],
                'technical': ['technical', 'system', 'technology', 'software', 'platform'],
                'legal': ['legal', 'law', 'act', 'section', 'provision', 'clause'],
                'general': []  # Default category
            }
        
        df = df.copy()
        df['category'] = 'general'  # Default category
        
        for category, keywords in category_keywords.items():
            if not keywords:  # Skip empty keyword lists
                continue
                
            # Create regex pattern for keywords
            pattern = '|'.join([rf'\b{keyword}\b' for keyword in keywords])
            
            # Find comments containing these keywords
            mask = df['comment'].str.contains(pattern, case=False, na=False)
            df.loc[mask, 'category'] = category
        
        # Log category distribution
        category_counts = df['category'].value_counts()
        self.logger.info(f"Comment categorization: {dict(category_counts)}")
        
        return df
    
    def extract_metadata(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Extract metadata and statistics from the dataset"""
        metadata = {
            'total_comments': len(df),
            'columns': list(df.columns),
            'comment_stats': {
                'min_length': df['comment'].str.len().min(),
                'max_length': df['comment'].str.len().max(),
                'avg_length': df['comment'].str.len().mean(),
                'median_length': df['comment'].str.len().median()
            }
        }
        
        # Add category distribution if available
        if 'category' in df.columns:
            metadata['category_distribution'] = df['category'].value_counts().to_dict()
        
        # Add timestamp range if available
        if 'timestamp' in df.columns and not df['timestamp'].isna().all():
            valid_timestamps = df['timestamp'].dropna()
            if len(valid_timestamps) > 0:
                metadata['timestamp_range'] = {
                    'earliest': valid_timestamps.min(),
                    'latest': valid_timestamps.max(),
                    'span_days': (valid_timestamps.max() - valid_timestamps.min()).days
                }
        
        # Add stakeholder info if available
        if 'stakeholder' in df.columns:
            metadata['unique_stakeholders'] = df['stakeholder'].nunique()
            metadata['top_stakeholders'] = df['stakeholder'].value_counts().head().to_dict()
        
        return metadata
    
    def process_data(self, file_path: Union[str, Path], 
                    auto_categorize: bool = True,
                    category_keywords: Optional[Dict[str, List[str]]] = None,
                    **load_kwargs) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Complete data processing pipeline
        
        Args:
            file_path: Path to data file
            auto_categorize: Whether to automatically categorize comments
            category_keywords: Custom category keywords
            **load_kwargs: Additional arguments for data loading
            
        Returns:
            Tuple of (processed DataFrame, processing report)
        """
        self.logger.info(f"Starting data processing for {file_path}")
        
        try:
            # Load data
            df = self.load_data(file_path, **load_kwargs)
            
            # Normalize column names
            df = self.normalize_column_names(df)
            
            # Validate and clean data
            df, validation_report = self.validate_data(df)
            
            # Categorize comments if requested
            if auto_categorize:
                df = self.categorize_comments(df, category_keywords)
            
            # Extract metadata
            metadata = self.extract_metadata(df)
            
            # Create processing report
            processing_report = {
                'file_path': str(file_path),
                'processing_timestamp': datetime.now().isoformat(),
                'validation_report': validation_report,
                'metadata': metadata,
                'success': True
            }
            
            self.logger.info(f"Data processing completed successfully. Final dataset: {len(df)} comments")
            return df, processing_report
            
        except Exception as e:
            error_report = {
                'file_path': str(file_path),
                'processing_timestamp': datetime.now().isoformat(),
                'error': str(e),
                'success': False
            }
            self.logger.error(f"Data processing failed: {e}")
            raise Exception(f"Data processing failed: {e}") from e
    
    def save_processed_data(self, df: pd.DataFrame, 
                           output_path: Union[str, Path],
                           format: str = 'csv') -> str:
        """
        Save processed data to file
        
        Args:
            df: DataFrame to save
            output_path: Output file path
            format: Output format ('csv', 'json', 'excel')
            
        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        
        try:
            if format.lower() == 'csv':
                df.to_csv(output_path, index=False, encoding='utf-8')
            elif format.lower() == 'json':
                df.to_json(output_path, orient='records', indent=2)
            elif format.lower() in ['excel', 'xlsx']:
                df.to_excel(output_path, index=False)
            else:
                raise ValueError(f"Unsupported output format: {format}")
            
            self.logger.info(f"Data saved to {output_path}")
            return str(output_path)
            
        except Exception as e:
            self.logger.error(f"Error saving data: {e}")
            raise

# Convenience functions
def load_and_process_data(file_path: Union[str, Path],
                         auto_categorize: bool = True,
                         **kwargs) -> Tuple[pd.DataFrame, Dict]:
    """
    Convenience function to load and process data
    
    Args:
        file_path: Path to data file
        auto_categorize: Whether to auto-categorize comments
        **kwargs: Additional processing arguments
        
    Returns:
        Tuple of (processed DataFrame, report)
    """
    processor = DataProcessor()
    return processor.process_data(file_path, auto_categorize=auto_categorize, **kwargs)

def extract_comments_list(df: pd.DataFrame) -> List[str]:
    """
    Extract list of comments from processed DataFrame
    
    Args:
        df: Processed DataFrame
        
    Returns:
        List of comment strings
    """
    if 'comment' not in df.columns:
        raise ValueError("DataFrame must have a 'comment' column")
    
    return df['comment'].tolist()

def get_comments_by_category(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Get comments grouped by category
    
    Args:
        df: DataFrame with 'comment' and 'category' columns
        
    Returns:
        Dictionary mapping categories to comment lists
    """
    if 'category' not in df.columns:
        return {'all_comments': df['comment'].tolist()}
    
    return df.groupby('category')['comment'].apply(list).to_dict()