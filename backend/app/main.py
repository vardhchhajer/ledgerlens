"""FastAPI Application Entry Point.

Implements Function 20: create_app()
Exposes RESTful endpoints for file ingestion, anomaly analysis orchestration,
results querying, and drill-down audit evidence.
"""

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.routers.analysis import router as analysis_router
from backend.app.routers.transactions import router as transactions_router
from backend.app.routers.upload import router as upload_router
from backend.app.routers.advanced_analytics import router as advanced_analytics_router
from backend.app.routers.data_sources import router as data_sources_router
from backend.app.routers.investigations import router as investigations_router
from backend.app.routers.auth import require_authenticated_user, router as auth_router
from backend.app.routers.environments import router as environments_router
from backend.app.routers.ai_assistant import router as ai_assistant_router


def create_app() -> FastAPI:
    """Instantiate and configure the FastAPI application (Function 20)."""
    application = FastAPI(
        title="AI-Powered Financial Audit Anomaly Detection Platform",
        description="Autonomous multi-detector financial audit assistant for Chartered Accountants.",
        version="1.0.0",
    )

    # Configure CORS for frontend access (Streamlit, React, etc.)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register API Routers
    audit_dependency = [Depends(require_authenticated_user)]
    application.include_router(upload_router, prefix="/api", tags=["Upload"], dependencies=audit_dependency)
    application.include_router(analysis_router, prefix="/api", tags=["Analysis"], dependencies=audit_dependency)
    application.include_router(transactions_router, prefix="/api", tags=["Transactions"], dependencies=audit_dependency)
    application.include_router(advanced_analytics_router, prefix="/api", tags=["Advanced analytics"], dependencies=audit_dependency)
    application.include_router(investigations_router, prefix="/api", tags=["Investigations"], dependencies=audit_dependency)
    application.include_router(data_sources_router, prefix="/api", tags=["Data sources"], dependencies=audit_dependency)
    application.include_router(environments_router, prefix="/api", tags=["Audit environments"], dependencies=audit_dependency)
    application.include_router(ai_assistant_router, prefix="/api", tags=["AI assistance"], dependencies=audit_dependency)
    application.include_router(auth_router, prefix="/api", tags=["Authentication"])

    @application.get("/health", tags=["System"])
    async def health_check():
        """Service liveness probe."""
        return {"status": "healthy", "service": "audit-anomaly-detection"}

    @application.get("/", tags=["System"])
    async def root():
        """Root API metadata."""
        return {
            "title": "AI-Powered Financial Audit Anomaly Detection Platform",
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/health",
        }

    return application


# Global application instance for ASGI servers (uvicorn backend.app.main:app)
app = create_app()
