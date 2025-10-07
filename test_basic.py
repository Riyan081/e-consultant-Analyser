#!/usr/bin/env python3
"""
Simple test script for eConsultation Analyzer
Tests basic functionality without relative imports
"""

import pandas as pd
import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

print("🧪 Testing eConsultation Analyzer Basic Functionality")
print("=" * 60)

try:
    # Test data loading
    print("📊 Loading sample data...")
    df = pd.read_csv("examples/sample_consultation_comments.csv")
    print(f"✅ Loaded {len(df)} comments successfully")
    print(f"   Columns: {list(df.columns)}")
    
    # Show first few comments
    print("\n📝 Sample Comments:")
    for i, row in df.head(3).iterrows():
        comment = row['comment'][:80] + "..." if len(row['comment']) > 80 else row['comment']
        print(f"   {i+1}. [{row['category']}] {comment}")
    
    # Test sentiment analysis (without transformers)
    print("\n🎭 Testing Sentiment Analysis...")
    from sentiment_analyzer import SentimentAnalyzer
    
    analyzer = SentimentAnalyzer(use_transformer=False)
    test_comments = df['comment'].head(5).tolist()
    
    sentiment_results = analyzer.analyze_batch(test_comments)
    print(f"✅ Analyzed {len(sentiment_results)} comments")
    
    # Show sentiment results
    for i, result in enumerate(sentiment_results[:3]):
        sentiment = result.get('ensemble', {}).get('sentiment', 'unknown')
        print(f"   Comment {i+1}: {sentiment}")
    
    # Test text summarization
    print("\n📄 Testing Text Summarization...")
    from summarizer import TextSummarizer
    
    summarizer = TextSummarizer(use_transformer=False)
    summary_results = summarizer.summarize_batch_comments(test_comments)
    print(f"✅ Generated {len(summary_results)} summaries")
    
    # Show first summary
    if summary_results:
        first_summary = summary_results[0]
        print(f"   Sample summary: {first_summary[:100]}...")
    
    # Test word cloud generator
    print("\n☁️ Testing Word Cloud Generation...")
    from wordcloud_generator import WordCloudGenerator
    
    output_dir = Path("output/test_basic")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    wordcloud_gen = WordCloudGenerator(output_dir=output_dir)
    wordcloud_files = wordcloud_gen.generate_basic_wordcloud(
        df['comment'].tolist()[:10], 
        filename="test_wordcloud.png"
    )
    print(f"✅ Generated word cloud: {wordcloud_files}")
    
    print("\n🎉 ALL TESTS PASSED!")
    print("✅ Basic functionality is working correctly")
    print(f"📁 Test outputs saved to: {output_dir}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("🚀 Ready to run full analysis!")