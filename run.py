"""Entry point — run with: .venv/Scripts/python run.py"""
import uvicorn
from config import settings

if __name__ == "__main__":
    print(f"Starting Context-1 Agent Harness on http://{settings.server_host}:{settings.server_port}")
    print(f"  Context-1 model : {settings.context1_model} @ {settings.context1_base_url}")
    print(f"  ChromaDB        : {settings.chroma_host}:{settings.chroma_port}/{settings.chroma_collection}")
    print(f"  Manager LLM     : {settings.manager_model} @ {settings.manager_base_url}")
    uvicorn.run(
        "server.app:app",
        host=settings.server_host,
        port=settings.server_port,
        reload=False,
        log_level="info",
    )
