#!/usr/bin/env python3
"""
Command-line interface for eConsultation Analyzer
Simple script to run analysis from the command line
"""

import argparse
import sys
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from econsultation_analyzer import analyze_econsultation_file

def setup_logging(verbose=False):
    """Setup logging configuration"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )

def main():
    """Main command line interface"""
    parser = argparse.ArgumentParser(
        description="eConsultation Analyzer - AI-powered analysis of consultation feedback"
    )
    
    parser.add_argument(
        "input_file",
        help="Path to input data file (CSV, JSON, Excel, or TXT)"
    )
    
    parser.add_argument(
        "-o", "--output",
        default="output",
        help="Output directory for results (default: output)"
    )
    
    parser.add_argument(
        "--no-transformer",
        action="store_true",
        help="Disable transformer models for faster processing"
    )
    
    parser.add_argument(
        "--no-wordclouds",
        action="store_true", 
        help="Skip word cloud generation"
    )
    
    parser.add_argument(
        "--no-categorize",
        action="store_true",
        help="Skip automatic categorization"
    )
    
    parser.add_argument(
        "--summary-length",
        choices=["short", "medium", "long"],
        default="medium",
        help="Target length for summaries (default: medium)"
    )
    
    parser.add_argument(
        "--export-formats",
        nargs="+",
        choices=["json", "csv", "excel"],
        default=["json", "csv"],
        help="Export formats (default: json csv)"
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    # Validate input file
    input_path = Path(args.input_file)
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        sys.exit(1)
    
    # Create output directory
    output_path = Path(args.output)
    output_path.mkdir(exist_ok=True)
    
    logger.info(f"Starting analysis of {input_path}")
    logger.info(f"Output directory: {output_path}")
    
    try:
        # Run analysis
        results = analyze_econsultation_file(
            file_path=input_path,
            output_dir=output_path,
            use_transformer=not args.no_transformer,
            export_formats=args.export_formats,
            auto_categorize=not args.no_categorize,
            generate_wordclouds=not args.no_wordclouds,
            summary_length=args.summary_length
        )
        
        # Print summary
        logger.info("Analysis completed successfully!")
        logger.info(f"Total comments analyzed: {results.get('total_comments', 0)}")
        
        if 'sentiment_analysis' in results:
            stats = results['sentiment_analysis']['overall_statistics']
            if 'sentiment_distribution' in stats:
                ensemble_dist = stats['sentiment_distribution'].get('ensemble', {})
                if ensemble_dist:
                    logger.info("Sentiment Distribution:")
                    for sentiment, data in ensemble_dist.items():
                        logger.info(f"  {sentiment.title()}: {data['count']} ({data['percentage']}%)")
        
        if 'exported_files' in results:
            logger.info("Generated files:")
            for format_type, file_path in results['exported_files'].items():
                logger.info(f"  {format_type.upper()}: {file_path}")
        
        if 'report_summary_file' in results:
            logger.info(f"Text report: {results['report_summary_file']}")
            
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE")
        print("="*60)
        
        if 'report_summary' in results:
            print(results['report_summary'])
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()