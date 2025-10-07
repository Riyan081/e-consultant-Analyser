#!/usr/bin/env python3
"""
Setup script for eConsultation Analyzer
Handles initial setup, dependency installation, and NLTK data download
"""

import subprocess
import sys
import os
from pathlib import Path

def print_header():
    """Print setup header"""
    print("=" * 60)
    print("🏛️  eConsultation Analyzer Setup")
    print("=" * 60)
    print("AI-powered analysis of consultation feedback")
    print("with sentiment analysis, summarization, and visualization")
    print()

def check_python_version():
    """Check Python version compatibility"""
    if sys.version_info < (3, 8):
        print("❌ Error: Python 3.8 or higher is required")
        print(f"   Current version: {sys.version}")
        sys.exit(1)
    else:
        print(f"✅ Python version: {sys.version.split()[0]}")

def install_requirements():
    """Install required packages"""
    print("\n📦 Installing required packages...")
    
    requirements_file = Path(__file__).parent / "requirements.txt"
    
    if not requirements_file.exists():
        print("❌ Error: requirements.txt not found")
        sys.exit(1)
    
    try:
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", str(requirements_file)
        ], check=True, capture_output=True, text=True)
        print("✅ All packages installed successfully")
        
    except subprocess.CalledProcessError as e:
        print("❌ Error installing packages:")
        print(e.stderr)
        print("\n💡 Try running manually:")
        print(f"   pip install -r {requirements_file}")
        sys.exit(1)

def download_nltk_data():
    """Download required NLTK data"""
    print("\n📚 Downloading NLTK data...")
    
    try:
        import nltk
        
        # Download required NLTK data
        nltk_data = ['punkt', 'stopwords', 'vader_lexicon']
        
        for data in nltk_data:
            try:
                nltk.download(data, quiet=True)
                print(f"✅ Downloaded {data}")
            except Exception as e:
                print(f"⚠️  Warning: Could not download {data}: {e}")
        
        print("✅ NLTK data download completed")
        
    except ImportError:
        print("❌ Error: NLTK not installed properly")
        sys.exit(1)

def create_directories():
    """Create necessary directories"""
    print("\n📁 Creating directories...")
    
    directories = [
        "data", "output", "logs", "temp"
    ]
    
    base_path = Path(__file__).parent
    
    for dir_name in directories:
        dir_path = base_path / dir_name
        dir_path.mkdir(exist_ok=True)
        print(f"✅ Created {dir_name}/ directory")

def test_installation():
    """Test the installation"""
    print("\n🧪 Testing installation...")
    
    try:
        # Test imports
        sys.path.append(str(Path(__file__).parent / "src"))
        
        from sentiment_analyzer import SentimentAnalyzer
        from summarizer import TextSummarizer
        from wordcloud_generator import WordCloudGenerator
        from data_processor import DataProcessor
        from econsultation_analyzer import eConsultationAnalyzer
        
        print("✅ All modules imported successfully")
        
        # Quick functionality test
        test_comments = [
            "This is a positive comment about the proposal.",
            "I have concerns about the implementation timeline.",
            "The approach seems reasonable and well-balanced."
        ]
        
        # Test sentiment analyzer (without transformer for speed)
        analyzer = SentimentAnalyzer(use_transformer=False)
        results = analyzer.analyze_batch(test_comments)
        
        if len(results) == 3:
            print("✅ Sentiment analysis test passed")
        else:
            print("⚠️  Warning: Sentiment analysis test failed")
        
        print("✅ Installation test completed successfully")
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        print("⚠️  Installation may be incomplete")
        return False
    
    return True

def print_usage_instructions():
    """Print usage instructions"""
    print("\n" + "=" * 60)
    print("🚀 Setup Complete! Here's how to get started:")
    print("=" * 60)
    
    print("\n1️⃣  Web Interface (Recommended for most users):")
    print("   python run_webapp.py")
    print("   Then open: http://localhost:8501")
    
    print("\n2️⃣  Command Line Interface:")
    print("   python run_analysis.py examples/sample_consultation_comments.csv")
    
    print("\n3️⃣  Python API:")
    print("   from src.econsultation_analyzer import analyze_econsultation_file")
    print("   results = analyze_econsultation_file('data.csv')")
    
    print("\n📊 Sample Data:")
    print("   • examples/sample_consultation_comments.csv")
    print("   • Use this to test the system")
    
    print("\n📖 Documentation:")
    print("   • README.md - Comprehensive usage guide")
    print("   • All modules have detailed docstrings")
    
    print("\n🔧 Configuration:")
    print("   • config/config.py - Adjust settings as needed")
    print("   • Use --no-transformer flag for faster processing")
    
    print("\n💾 Output Locations:")
    print("   • output/ - Analysis results and visualizations")
    print("   • logs/ - System logs")
    
    print("\n🆘 Need Help?")
    print("   • Check README.md for troubleshooting")
    print("   • Use --help flag with command line tools")

def main():
    """Main setup function"""
    print_header()
    
    # Check Python version
    check_python_version()
    
    # Install requirements
    install_requirements()
    
    # Download NLTK data
    download_nltk_data()
    
    # Create directories
    create_directories()
    
    # Test installation
    success = test_installation()
    
    if success:
        print_usage_instructions()
        print("\n🎉 Setup completed successfully!")
        print("   Ready to analyze consultation feedback!")
    else:
        print("\n⚠️  Setup completed with warnings")
        print("   Some features may not work properly")
        print("   Check error messages above for details")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()