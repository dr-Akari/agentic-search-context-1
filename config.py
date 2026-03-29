from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # vLLM endpoint serving chromadb/context-1
    context1_base_url: str = "http://localhost:8001/v1"
    context1_api_key: str = "none"
    context1_model: str = "context-1"

    # Manager LLM (any OpenAI-compatible endpoint)
    manager_base_url: str = "http://localhost:8002/v1"
    manager_api_key: str = "none"
    manager_model: str = "llama-3-70b"

    # ChromaDB
    chroma_host: str = "localhost"
    chroma_port: int = 8000
    chroma_collection: str = "documents"

    # Agent behaviour
    max_trajectory_length: int = 20
    context_window: int = 32768
    soft_threshold: int = 24576   # 75%  — pruning suggestions, truncated results
    hard_threshold: int = 28672   # 87.5% — only prune_chunks or conclude

    # Server
    server_host: str = "0.0.0.0"
    server_port: int = 7860


settings = Settings()
