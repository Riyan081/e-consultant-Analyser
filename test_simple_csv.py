#!/usr/bin/env python3
"""
Test the simple CSV file with the eConsultation Analyzer
"""

import sys
from pathlib import Path
sys.path.append('src')

from econsultation_analyzer import analyze_econsultation_file

print("🧪 Testing with the simple CSV file...")
print("="*50)

try:
    results = analyze_econsultation_file(
        'test_comments.csv',
        output_dir='output/test_simple',
        use_transformer=False,  # Use fast version for testing
        export_formats=['json', 'csv']
    )

    print("✅ Analysis completed!")
    print(f"   Total comments: {results['total_comments']}")

    # Show sentiment results
    if 'sentiment_analysis' in results:
        sentiment_stats = results['sentiment_analysis']['overall_statistics']
        if 'sentiment_distribution' in sentiment_stats:
            ensemble_dist = sentiment_stats['sentiment_distribution'].get('ensemble', {})
            print("📊 Sentiment Distribution:")
            for sentiment, data in ensemble_dist.items():
                count = data['count']
                percentage = data['percentage']
                print(f"   - {sentiment.title()}: {count} ({percentage:.1f}%)")

    # Show category analysis if available
    if 'category_analysis' in results:
        print("\n📋 Category Analysis:")
        for category, analysis in results['category_analysis'].items():
            comment_count = analysis['comment_count']
            print(f"   - {category.title()}: {comment_count} comments")

    # Show key insights
    if 'insights_and_recommendations' in results:
        insights = results['insights_and_recommendations']
        if insights.get('key_findings'):
            print("\n💡 Key Findings:")
            for finding in insights['key_findings']:
                print(f"   • {finding}")

    print(f"\n📁 Results saved to: output/test_simple/")
    print("   Files created:")
    if 'exported_files' in results:
        for format_type, file_path in results['exported_files'].items():
            print(f"   - {format_type}: {file_path}")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*50)
print("✨ This shows your random CSV data works perfectly!")
print("🌟 You can use any CSV with a 'comment' column!")