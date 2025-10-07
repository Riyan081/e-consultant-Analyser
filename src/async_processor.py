"""
Asynchronous Processing Module for eConsultation Analyzer
Handles large-scale processing with background tasks and progress tracking
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Callable, Any, Optional
from datetime import datetime
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from enum import Enum
import uuid

class TaskStatus(Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

@dataclass
class ProcessingTask:
    """Represents a processing task"""
    task_id: str
    file_path: str
    config: Dict[str, Any]
    status: TaskStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    progress: float = 0.0
    total_comments: int = 0
    processed_comments: int = 0
    error_message: Optional[str] = None
    result_path: Optional[str] = None

class AsyncAnalysisProcessor:
    """
    Asynchronous processor for handling large-scale consultation analysis
    """
    
    def __init__(self, max_workers: int = 4, task_storage_dir: Optional[Path] = None):
        self.logger = logging.getLogger(__name__)
        self.max_workers = max_workers
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.tasks: Dict[str, ProcessingTask] = {}
        self.task_storage_dir = task_storage_dir or Path("tasks")
        self.task_storage_dir.mkdir(exist_ok=True)
        
    async def submit_analysis_task(self, file_path: str, config: Dict[str, Any]) -> str:
        """Submit an analysis task and return task ID"""
        task_id = str(uuid.uuid4())
        
        task = ProcessingTask(
            task_id=task_id,
            file_path=file_path,
            config=config,
            status=TaskStatus.PENDING,
            created_at=datetime.now()
        )
        
        self.tasks[task_id] = task
        self._save_task(task)
        
        # Submit to thread pool
        future = self.executor.submit(self._process_task, task)
        
        self.logger.info(f"Submitted task {task_id} for processing")
        return task_id
    
    def _process_task(self, task: ProcessingTask) -> None:
        """Process a single analysis task"""
        try:
            from .econsultation_analyzer import eConsultationAnalyzer
            
            task.status = TaskStatus.PROCESSING
            task.started_at = datetime.now()
            self._save_task(task)
            
            # Initialize analyzer
            analyzer = eConsultationAnalyzer(
                output_dir=Path("output") / task.task_id,
                use_transformer=task.config.get('use_transformer', True)
            )
            
            # Custom progress callback
            def progress_callback(step: str, progress: float, processed: int, total: int):
                task.progress = progress
                task.processed_comments = processed
                task.total_comments = total
                self._save_task(task)
                self.logger.info(f"Task {task.task_id}: {step} - {progress:.1f}%")
            
            # Run analysis with progress tracking
            results = analyzer.analyze_from_file_with_progress(
                file_path=task.file_path,
                progress_callback=progress_callback,
                **task.config
            )
            
            # Save results
            result_path = self.task_storage_dir / f"{task.task_id}_results.json"
            with open(result_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.now()
            task.result_path = str(result_path)
            task.progress = 100.0
            
        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error_message = str(e)
            task.completed_at = datetime.now()
            self.logger.error(f"Task {task.task_id} failed: {e}")
        
        finally:
            self._save_task(task)
    
    def get_task_status(self, task_id: str) -> Optional[ProcessingTask]:
        """Get current status of a task"""
        return self.tasks.get(task_id)
    
    def get_all_tasks(self) -> List[ProcessingTask]:
        """Get all tasks"""
        return list(self.tasks.values())
    
    def cancel_task(self, task_id: str) -> bool:
        """Cancel a pending task"""
        if task_id not in self.tasks:
            return False
        
        task = self.tasks[task_id]
        if task.status == TaskStatus.PENDING:
            task.status = TaskStatus.CANCELLED
            self._save_task(task)
            return True
        
        return False
    
    def _save_task(self, task: ProcessingTask) -> None:
        """Save task state to disk"""
        task_file = self.task_storage_dir / f"{task.task_id}.json"
        with open(task_file, 'w') as f:
            json.dump(asdict(task), f, indent=2, default=str)
    
    def load_tasks(self) -> None:
        """Load tasks from disk on startup"""
        for task_file in self.task_storage_dir.glob("*.json"):
            if not task_file.name.endswith("_results.json"):
                try:
                    with open(task_file, 'r') as f:
                        task_data = json.load(f)
                    
                    # Convert datetime strings back to datetime objects
                    for date_field in ['created_at', 'started_at', 'completed_at']:
                        if task_data.get(date_field):
                            task_data[date_field] = datetime.fromisoformat(task_data[date_field])
                    
                    task = ProcessingTask(**task_data)
                    self.tasks[task.task_id] = task
                    
                except Exception as e:
                    self.logger.error(f"Failed to load task from {task_file}: {e}")

# Global async processor instance
async_processor = AsyncAnalysisProcessor()

# FastAPI endpoints for async processing
def create_async_api():
    """Create FastAPI app for async processing"""
    try:
        from fastapi import FastAPI, HTTPException, BackgroundTasks
        from fastapi.responses import FileResponse
        import uvicorn
        
        app = FastAPI(title="eConsultation Async Processor")
        
        @app.post("/analyze/")
        async def submit_analysis(file_path: str, config: Dict[str, Any]):
            """Submit analysis task"""
            task_id = await async_processor.submit_analysis_task(file_path, config)
            return {"task_id": task_id, "status": "submitted"}
        
        @app.get("/task/{task_id}")
        async def get_task_status(task_id: str):
            """Get task status"""
            task = async_processor.get_task_status(task_id)
            if not task:
                raise HTTPException(status_code=404, detail="Task not found")
            return asdict(task)
        
        @app.get("/tasks/")
        async def get_all_tasks():
            """Get all tasks"""
            tasks = async_processor.get_all_tasks()
            return [asdict(task) for task in tasks]
        
        @app.post("/task/{task_id}/cancel")
        async def cancel_task(task_id: str):
            """Cancel a task"""
            success = async_processor.cancel_task(task_id)
            if not success:
                raise HTTPException(status_code=400, detail="Cannot cancel task")
            return {"status": "cancelled"}
        
        @app.get("/task/{task_id}/results")
        async def download_results(task_id: str):
            """Download task results"""
            task = async_processor.get_task_status(task_id)
            if not task or task.status != TaskStatus.COMPLETED:
                raise HTTPException(status_code=404, detail="Results not available")
            
            return FileResponse(task.result_path, filename=f"analysis_{task_id}.json")
        
        return app
    
    except ImportError:
        logging.warning("FastAPI not available for async processing")
        return None