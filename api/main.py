"""
FastAPI REST API for eConsultation Analyzer
Provides programmatic access to all analysis features
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import pandas as pd
import json
import logging
import asyncio
from pathlib import Path
import tempfile
import sys
import os
from datetime import datetime
import uuid

# Add the src directory to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from econsultation_analyzer import eConsultationAnalyzer
from ai_assistant import consultation_chatbot
from advanced_analytics import advanced_analyzer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="eConsultation Analyzer API",
    description="AI-powered analysis of stakeholder feedback from eConsultation processes",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Request/Response models
class AnalysisRequest(BaseModel):
    use_transformer: bool = True
    auto_categorize: bool = True
    generate_wordclouds: bool = True
    summary_length: str = "medium"

class CommentAnalysisRequest(BaseModel):
    comments: List[str]
    use_transformer: bool = True
    generate_wordclouds: bool = True
    summary_length: str = "medium"

class ChatRequest(BaseModel):
    message: str
    user_id: str = "anonymous"

class TopicModelingRequest(BaseModel):
    texts: List[str]
    n_topics: int = 5
    method: str = "lda"

class ClusteringRequest(BaseModel):
    texts: List[str]
    method: str = "auto"
    n_clusters: Optional[int] = None

class AnalysisResponse(BaseModel):
    job_id: str
    status: str
    message: str

# In-memory job storage (use Redis/database in production)
jobs = {}

def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Simple token verification (implement proper authentication in production)"""
    # For demo purposes, accept any token
    # In production, verify JWT tokens or API keys
    if not credentials.credentials:
        raise HTTPException(status_code=401, detail="Invalid token")
    return credentials.credentials

@app.get("/")
async def root():
    """API health check"""
    return {
        "message": "eConsultation Analyzer API",
        "version": "2.0.0",
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "endpoints": {
            "analysis": "/analyze/file",
            "comments": "/analyze/comments", 
            "chat": "/chat",
            "advanced": "/advanced/*",
            "jobs": "/jobs/{job_id}",
            "docs": "/docs"
        }
    }

@app.post("/analyze/file", response_model=AnalysisResponse)
async def analyze_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    use_transformer: bool = True,
    auto_categorize: bool = True,
    generate_wordclouds: bool = True,
    summary_length: str = "medium",
    token: str = Depends(verify_token)
):
    """Analyze uploaded consultation file"""
    
    # Validate file
    if not file.filename.endswith(('.csv', '.json', '.xlsx', '.txt')):
        raise HTTPException(status_code=400, detail="Unsupported file format")
    
    job_id = str(uuid.uuid4())
    
    # Initialize job
    jobs[job_id] = {
        "id": job_id,
        "status": "processing",
        "created_at": datetime.now().isoformat(),
        "progress": 0,
        "message": "Analysis started",
        "results": None
    }
    
    # Start background analysis
    background_tasks.add_task(
        process_file_analysis,
        job_id=job_id,
        file_content=await file.read(),
        filename=file.filename,
        use_transformer=use_transformer,
        auto_categorize=auto_categorize,
        generate_wordclouds=generate_wordclouds,
        summary_length=summary_length
    )
    
    return AnalysisResponse(
        job_id=job_id,
        status="accepted",
        message="Analysis job started. Use /jobs/{job_id} to check progress."
    )

@app.post("/analyze/comments")
async def analyze_comments(
    request: CommentAnalysisRequest,
    background_tasks: BackgroundTasks,
    token: str = Depends(verify_token)
):
    """Analyze a list of comments directly"""
    
    if not request.comments:
        raise HTTPException(status_code=400, detail="No comments provided")
    
    job_id = str(uuid.uuid4())
    
    jobs[job_id] = {
        "id": job_id,
        "status": "processing",
        "created_at": datetime.now().isoformat(),
        "progress": 0,
        "message": "Analysis started",
        "results": None
    }
    
    background_tasks.add_task(
        process_comments_analysis,
        job_id=job_id,
        comments=request.comments,
        use_transformer=request.use_transformer,
        generate_wordclouds=request.generate_wordclouds,
        summary_length=request.summary_length
    )
    
    return AnalysisResponse(
        job_id=job_id,
        status="accepted",
        message="Analysis job started. Use /jobs/{job_id} to check progress."
    )

@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str, token: str = Depends(verify_token)):
    """Get analysis job status and results"""
    
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return jobs[job_id]

@app.post("/chat")
async def chat_with_assistant(request: ChatRequest):
    """Chat with AI assistant"""
    
    try:
        response = consultation_chatbot.get_response(
            request.message, 
            user_id=request.user_id
        )
        
        return {
            "response": response["message"],
            "type": response.get("type", "general"),
            "confidence": response.get("confidence", 0.5),
            "suggestions": response.get("suggestions", []),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")

@app.post("/advanced/topic-modeling")
async def topic_modeling(
    request: TopicModelingRequest,
    token: str = Depends(verify_token)
):
    """Perform topic modeling on texts"""
    
    try:
        results = advanced_analyzer.perform_topic_modeling(
            request.texts,
            n_topics=request.n_topics,
            method=request.method
        )
        
        return {
            "results": results,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Topic modeling error: {str(e)}")

@app.post("/advanced/clustering")
async def clustering_analysis(
    request: ClusteringRequest,
    token: str = Depends(verify_token)
):
    """Perform comment clustering"""
    
    try:
        results = advanced_analyzer.perform_comment_clustering(
            request.texts,
            method=request.method,
            n_clusters=request.n_clusters
        )
        
        return {
            "results": results,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Clustering error: {str(e)}")

@app.get("/advanced/stats")
async def get_analysis_stats():
    """Get overall analysis statistics"""
    
    return {
        "total_jobs": len(jobs),
        "completed_jobs": len([j for j in jobs.values() if j["status"] == "completed"]),
        "failed_jobs": len([j for j in jobs.values() if j["status"] == "error"]),
        "chat_stats": consultation_chatbot.get_consultation_stats(),
        "timestamp": datetime.now().isoformat()
    }

@app.get("/export/{job_id}/{format}")
async def export_results(
    job_id: str, 
    format: str,
    token: str = Depends(verify_token)
):
    """Export analysis results in different formats"""
    
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    if job["status"] != "completed" or not job["results"]:
        raise HTTPException(status_code=400, detail="Job not completed or no results")
    
    try:
        if format.lower() == "json":
            return JSONResponse(content=job["results"])
        
        elif format.lower() == "csv":
            # Create CSV from results (simplified)
            temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False)
            
            # Extract key metrics for CSV
            results = job["results"]
            csv_data = []
            
            if "sentiment_analysis" in results:
                sentiment_stats = results["sentiment_analysis"]["overall_statistics"]
                if "sentiment_distribution" in sentiment_stats:
                    for method, distribution in sentiment_stats["sentiment_distribution"].items():
                        for sentiment, data in distribution.items():
                            csv_data.append({
                                "metric": "sentiment",
                                "method": method,
                                "category": sentiment,
                                "count": data.get("count", 0),
                                "percentage": data.get("percentage", 0)
                            })
            
            df = pd.DataFrame(csv_data)
            df.to_csv(temp_file.name, index=False)
            temp_file.close()
            
            return FileResponse(
                temp_file.name,
                media_type="text/csv",
                filename=f"analysis_{job_id}.csv"
            )
        
        else:
            raise HTTPException(status_code=400, detail="Unsupported format")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Export error: {str(e)}")

# Background task functions
async def process_file_analysis(
    job_id: str,
    file_content: bytes,
    filename: str,
    use_transformer: bool,
    auto_categorize: bool,
    generate_wordclouds: bool,
    summary_length: str
):
    """Background task for file analysis"""
    
    try:
        # Update progress
        jobs[job_id]["progress"] = 10
        jobs[job_id]["message"] = "Loading file..."
        
        # Save file temporarily
        with tempfile.NamedTemporaryFile(mode='wb', suffix=Path(filename).suffix, delete=False) as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name
        
        jobs[job_id]["progress"] = 30
        jobs[job_id]["message"] = "Initializing analyzer..."
        
        # Initialize analyzer
        output_dir = Path("api_output") / job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        
        analyzer = eConsultationAnalyzer(
            output_dir=output_dir,
            use_transformer=use_transformer
        )
        
        jobs[job_id]["progress"] = 50
        jobs[job_id]["message"] = "Running analysis..."
        
        # Perform analysis
        results = analyzer.analyze_from_file(
            temp_file_path,
            auto_categorize=auto_categorize,
            generate_wordclouds=generate_wordclouds,
            summary_length=summary_length
        )
        
        jobs[job_id]["progress"] = 90
        jobs[job_id]["message"] = "Generating report..."
        
        # Generate report
        report_summary = analyzer.generate_report_summary(results)
        results['report_summary'] = report_summary
        
        # Clean up temp file
        os.unlink(temp_file_path)
        
        # Update job
        jobs[job_id]["progress"] = 100
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["message"] = "Analysis completed successfully"
        jobs[job_id]["results"] = results
        jobs[job_id]["completed_at"] = datetime.now().isoformat()
        
    except Exception as e:
        logger.error(f"Analysis failed for job {job_id}: {str(e)}")
        jobs[job_id]["status"] = "error"
        jobs[job_id]["message"] = f"Analysis failed: {str(e)}"
        jobs[job_id]["error"] = str(e)

async def process_comments_analysis(
    job_id: str,
    comments: List[str],
    use_transformer: bool,
    generate_wordclouds: bool,
    summary_length: str
):
    """Background task for comments analysis"""
    
    try:
        jobs[job_id]["progress"] = 20
        jobs[job_id]["message"] = "Initializing analyzer..."
        
        output_dir = Path("api_output") / job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        
        analyzer = eConsultationAnalyzer(
            output_dir=output_dir,
            use_transformer=use_transformer
        )
        
        jobs[job_id]["progress"] = 60
        jobs[job_id]["message"] = "Running analysis..."
        
        # Perform analysis
        results = analyzer.analyze_comments(
            comments=comments,
            generate_wordclouds=generate_wordclouds,
            summary_length=summary_length
        )
        
        jobs[job_id]["progress"] = 90
        jobs[job_id]["message"] = "Generating report..."
        
        # Generate report
        report_summary = analyzer.generate_report_summary(results)
        results['report_summary'] = report_summary
        
        # Update job
        jobs[job_id]["progress"] = 100
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["message"] = "Analysis completed successfully"
        jobs[job_id]["results"] = results
        jobs[job_id]["completed_at"] = datetime.now().isoformat()
        
    except Exception as e:
        logger.error(f"Comments analysis failed for job {job_id}: {str(e)}")
        jobs[job_id]["status"] = "error"
        jobs[job_id]["message"] = f"Analysis failed: {str(e)}"
        jobs[job_id]["error"] = str(e)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)