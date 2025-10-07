# 🏛️ eConsultation Analyzer v2.0

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.0+-red.svg)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

**🚀 NEW: Complete AI-Powered Analysis Tool with Smart Recommendations & Enhanced Visualizations**

**AI-powered analysis of stakeholder feedback with comprehensive sentiment analysis, smart recommendations engine, and interactive visualizations.**

## 🚀 🎯 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the complete application
python -m streamlit run complete_app.py

# 3. Open browser to: http://localhost:8501
# 4. Upload your CSV file and get AI recommendations!
```

## ✨ What's New in v2.0

### 🤖 Smart AI Recommendations Engine
- **Actionable insights** like "Address cost concerns by..." 
- **Priority assessment** (High/Medium/Low risk)
- **Specific action plans** based on feedback analysis
- **Communication strategies** for stakeholder engagement

### 📈 Enhanced Visualizations Dashboard
- **📈 Sentiment trends** over time
- **🌦️ Interactive heatmaps** by category  
- **☁️ Word clouds** for theme visualization
- **🎯 AI confidence analysis** charts

### ⚡ Performance Optimization
- **Smart caching** for faster processing
- **Optimized data handling** for large files
- **Background processing** for better UX

**📄 [Complete User Guide](USER_GUIDE.md)** - Detailed setup and usage instructions

---

## 🎯 Problem Statement

The eConsultation module allows stakeholders to submit comments and suggestions on proposed amendments/draft legislations through online platforms. When substantial volumes of feedback are received, there's a risk of certain observations being inadvertently overlooked. This system leverages AI to ensure systematic analysis of all feedback through:

- **Sentiment Analysis**: Automated classification of stakeholder sentiment (positive, negative, neutral)
- **Text Summarization**: Intelligent extraction of key points and concerns from comments
- **Word Cloud Generation**: Visual representation of most frequently mentioned keywords and themes
- **Category-based Analysis**: Automatic grouping and analysis by topic areas
- **Comprehensive Reporting**: Detailed insights and actionable recommendations

## 🚀 Features

### Core Analysis Capabilities
- **Multi-method Sentiment Analysis**: Uses VADER, TextBlob, and Transformer models for accurate sentiment classification
- **Advanced Text Summarization**: Both extractive and abstractive summarization using LSA, LexRank, TextRank, and BART models
- **Rich Visualizations**: Word clouds, frequency charts, sentiment distribution graphs
- **Intelligent Categorization**: Automatic classification of comments by topic (compliance, financial, legal, etc.)
- **Batch Processing**: Efficient handling of large volumes of comments
- **Multiple Input Formats**: Supports CSV, JSON, Excel, and plain text files

### User Interface Options
- **Streamlit Web App**: Intuitive web-based interface for non-technical users
- **Python API**: Comprehensive programmatic interface for developers
- **Command-line Tools**: Scripts for automated processing workflows

### Export & Reporting
- **Multiple Export Formats**: JSON, CSV, Excel, PDF reports
- **Comprehensive Dashboards**: Interactive visualizations with Plotly
- **Detailed Statistics**: Comment length analysis, vocabulary richness, theme extraction
- **Actionable Insights**: AI-generated recommendations and key findings

## 📋 Requirements

- Python 3.8 or higher
- 4GB+ RAM recommended for transformer models
- Internet connection for initial model downloads

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-org/econsultation-analyzer.git
cd econsultation-analyzer
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\\Scripts\\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data (First run only)
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

## 🎮 Quick Start

### Option 1: Web Interface (Recommended for most users)
```bash
streamlit run src/streamlit_app.py
```
Then open your browser to `http://localhost:8501`

### Option 2: Python API
```python
from src.econsultation_analyzer import analyze_econsultation_file

# Analyze a file with all features
results = analyze_econsultation_file(
    file_path="data/sample_comments.csv",
    output_dir="output",
    use_transformer=True,
    export_formats=['json', 'csv', 'excel']
)

# Print summary
print(results['report_summary'])
```

### Option 3: Individual Components
```python
from src.sentiment_analyzer import SentimentAnalyzer
from src.summarizer import TextSummarizer
from src.wordcloud_generator import WordCloudGenerator

# Sample comments
comments = [
    "The new regulation will impose significant costs on small businesses.",
    "I strongly support this amendment as it provides necessary clarity.",
    "The timeline for implementation seems too aggressive."
]

# Sentiment Analysis
analyzer = SentimentAnalyzer(use_transformer=True)
sentiment_results = analyzer.analyze_batch(comments)
print(f"Sentiment Results: {sentiment_results}")

# Text Summarization
summarizer = TextSummarizer(use_transformer=True)
summary = summarizer.generate_overall_summary(comments)
print(f"Summary: {summary['overall_summary']}")

# Word Cloud Generation
from pathlib import Path
wordcloud_gen = WordCloudGenerator(output_dir=Path("output"))
wordcloud_files = wordcloud_gen.generate_comprehensive_analysis(comments)
print(f"Generated visualizations: {wordcloud_files}")
```

## 📊 Input Data Formats

The system automatically detects and processes multiple file formats:

### CSV Format
```csv
id,comment,timestamp,category,stakeholder
1,"The proposed changes will significantly impact...",2024-01-15,financial,Company ABC
2,"I appreciate the effort to modernize...",2024-01-16,general,Individual User
```

### JSON Format
```json
{
  "comments": [
    {
      "id": 1,
      "comment": "The proposed changes will significantly impact...",
      "timestamp": "2024-01-15",
      "category": "financial",
      "stakeholder": "Company ABC"
    }
  ]
}
```

### Excel Format
Supports .xlsx and .xls files with automatic column detection.

### Plain Text Format
One comment per line:
```
The proposed changes will significantly impact our operations.
I appreciate the effort to modernize the regulatory framework.
The timeline for implementation seems too aggressive.
```

## 🔧 Configuration

### Analysis Options
```python
from src.econsultation_analyzer import eConsultationAnalyzer

analyzer = eConsultationAnalyzer(
    output_dir="output",           # Output directory
    use_transformer=True           # Use AI models (slower but more accurate)
)

results = analyzer.analyze_from_file(
    file_path="data.csv",
    auto_categorize=True,          # Automatic topic categorization
    generate_wordclouds=True,      # Create visualizations
    summary_length='medium'        # 'short', 'medium', or 'long'
)
```

### Custom Categories
```python
custom_categories = {
    'compliance': ['compliance', 'regulation', 'mandatory'],
    'financial': ['cost', 'fee', 'budget', 'funding'],
    'technical': ['system', 'software', 'platform'],
    'timeline': ['deadline', 'schedule', 'duration']
}

analyzer.analyze_from_file(
    file_path="data.csv",
    category_keywords=custom_categories
)
```

## 📈 Output Examples

### Sentiment Analysis Results
```json
{
  "sentiment_analysis": {
    "overall_statistics": {
      "total_comments": 150,
      "sentiment_distribution": {
        "ensemble": {
          "positive": {"count": 60, "percentage": 40.0},
          "negative": {"count": 45, "percentage": 30.0},
          "neutral": {"count": 45, "percentage": 30.0}
        }
      }
    }
  }
}
```

### Generated Insights
- "Overall sentiment is predominantly negative (45% of comments)"
- "High negative sentiment indicates significant concerns from stakeholders"  
- "Top discussion themes: cost, implementation, timeline, compliance, clarity"
- "Priority should be given to addressing concerns in the 'financial' category"

### Visualizations Generated
- Overall word cloud showing keyword density
- Sentiment-specific word clouds (positive, negative, neutral)
- Frequency charts for top keywords
- Category comparison visualizations
- Sentiment distribution pie charts and bar graphs

## 🏗️ Architecture

The system is built with a modular architecture:

```
├── src/
│   ├── econsultation_analyzer.py    # Main orchestration module
│   ├── sentiment_analyzer.py        # Multi-method sentiment analysis
│   ├── summarizer.py               # Text summarization (extractive & abstractive)
│   ├── wordcloud_generator.py      # Visualization generation
│   ├── data_processor.py           # Data loading and preprocessing
│   └── streamlit_app.py            # Web interface
├── config/
│   └── config.py                   # Configuration settings
├── data/                           # Input data directory
├── output/                         # Generated outputs
├── examples/                       # Example datasets and usage
└── tests/                          # Unit tests
```

## 🧪 Example Datasets

Check the `examples/` directory for sample datasets:
- `sample_consultation_comments.csv` - Realistic consultation feedback examples
- `large_dataset_example.json` - Large-scale consultation data
- `categorized_feedback.xlsx` - Pre-categorized stakeholder comments

## 📊 Performance Benchmarks

| Dataset Size | Processing Time | Memory Usage | Transformer Models |
|-------------|----------------|--------------|-------------------|
| 100 comments | ~30 seconds | ~1GB | Yes |
| 500 comments | ~2 minutes | ~2GB | Yes |
| 1000 comments | ~5 minutes | ~3GB | Yes |
| 100 comments | ~10 seconds | ~500MB | No |

*Benchmarks on standard laptop with 8GB RAM, results may vary*

## 🔍 Advanced Usage

### Batch Processing Script
```python
from pathlib import Path
from src.econsultation_analyzer import analyze_econsultation_file

# Process multiple files
data_dir = Path("consultation_data")
output_dir = Path("analysis_results")

for data_file in data_dir.glob("*.csv"):
    print(f"Processing {data_file.name}...")
    
    results = analyze_econsultation_file(
        file_path=data_file,
        output_dir=output_dir / data_file.stem,
        use_transformer=True
    )
    
    print(f"Completed: {data_file.name}")
    print(f"Total comments: {results['total_comments']}")
    print("---")
```

### Custom Sentiment Analysis
```python
from src.sentiment_analyzer import SentimentAnalyzer

analyzer = SentimentAnalyzer(use_transformer=True)

# Analyze single comment with detailed breakdown
comment = "The proposed regulation will impose significant costs but improve safety."
result = analyzer.analyze_single_comment(comment)

print(f"VADER Score: {result['vader']['compound']}")
print(f"TextBlob Polarity: {result['textblob']['polarity']}")
print(f"Transformer Confidence: {result['transformer']['confidence']}")
print(f"Final Sentiment: {result['ensemble']['sentiment']}")
```

### Custom Summarization
```python
from src.summarizer import TextSummarizer

summarizer = TextSummarizer(use_transformer=True)

# Different summarization approaches
comments = ["list", "of", "comments"]

# Extractive summarization
extractive = summarizer.summarize_with_sumy(
    " ".join(comments), 
    sentences_count=3, 
    method='lexrank'
)

# Abstractive summarization
abstractive = summarizer.summarize_with_transformer(
    " ".join(comments),
    max_length=150
)
```

## 🐛 Troubleshooting

### Common Issues

**Memory Errors with Large Datasets**
- Solution: Set `use_transformer=False` for datasets > 2000 comments
- Alternative: Process in smaller batches

**Slow Performance**
- Disable transformer models: `use_transformer=False`
- Reduce visualization generation: `generate_wordclouds=False`
- Use smaller summary length: `summary_length='short'`

**Module Import Errors**
```bash
# Ensure you're in the correct directory and virtual environment is active
pip install -r requirements.txt

# If using Jupyter notebooks, install kernel
python -m ipykernel install --user --name econsultation
```

**NLTK Data Missing**
```python
import nltk
nltk.download('all')  # Downloads all required NLTK data
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup
```bash
git clone https://github.com/your-org/econsultation-analyzer.git
cd econsultation-analyzer
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Development dependencies
```

### Running Tests
```bash
pytest tests/
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Transformers Library**: Hugging Face for pre-trained models
- **NLTK**: Natural Language Toolkit for text processing
- **VADER Sentiment**: For lexicon-based sentiment analysis
- **Sumy**: For extractive text summarization algorithms
- **WordCloud**: For beautiful word cloud visualizations
- **Streamlit**: For the intuitive web interface

## 📞 Support

For questions, bug reports, or feature requests:
- 📧 Email: support@econsultation-analyzer.com
- 🐛 Issues: [GitHub Issues](https://github.com/your-org/econsultation-analyzer/issues)
- 📖 Documentation: [Full Documentation](https://econsultation-analyzer.readthedocs.io)

---

**Built with ❤️ for better public consultation processes**