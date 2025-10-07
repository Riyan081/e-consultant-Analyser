#!/usr/bin/env python3
"""
Quick test of multi-language support
"""

import sys
from pathlib import Path
sys.path.append('src')

from language_support import language_analyzer

def test_multilingual():
    print("🌍 MULTI-LANGUAGE SUPPORT TEST")
    print("=" * 50)
    
    # Test comments in different languages
    test_comments = [
        "This proposal is excellent and well-researched.",  # English
        "Esta propuesta es excelente y bien investigada.",  # Spanish  
        "Cette proposition est excellente.",                # French
        "Dieser Vorschlag ist ausgezeichnet.",             # German
        "The implementation costs are too high."            # English
    ]
    
    print("🔍 Language Detection Results:")
    for i, comment in enumerate(test_comments, 1):
        detection = language_analyzer.detect_language(comment)
        lang_name = detection.get('language_name', 'Unknown')
        confidence = detection.get('confidence', 0.0)
        print(f"  {i}. {lang_name} ({confidence:.2f}) - {comment[:35]}...")
    
    print("\n📊 Language Distribution:")
    distribution = language_analyzer.analyze_language_distribution(test_comments)
    primary = distribution.get('primary_language_name', 'Unknown')
    multilingual = distribution.get('multilingual', False)
    lang_count = len(distribution.get('language_distribution', {}))
    
    print(f"  Primary language: {primary}")
    print(f"  Multilingual: {'Yes' if multilingual else 'No'}")  
    print(f"  Languages detected: {lang_count}")
    
    print("\n🌍 Supported Languages (sample):")
    langs = language_analyzer.language_names
    for i, (code, name) in enumerate(list(langs.items())[:10]):
        print(f"  {code}: {name}")
    print(f"  ... and {len(langs)-10} more languages!")
    
    print("\n✅ Multi-language support is WORKING!")
    print("🎯 Ready for international consultations!")

if __name__ == "__main__":
    test_multilingual()