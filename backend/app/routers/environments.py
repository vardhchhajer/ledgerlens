"""Saved, owner-isolated audit environments."""

from fastapi import APIRouter, HTTPException, Request, status

from backend.app.models.schemas import EnvironmentCreateRequest
from backend.app.storage.session_store import create_session, list_sessions


router = APIRouter()


def _owner(request: Request) -> str:
    user = getattr(request.state, "current_user", None)
    if not user or not user.get("email"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in to manage audit environments.")
    return str(user["email"])


@router.get("/environments")
async def get_environments(request: Request):
    """Return every saved local audit environment to any signed-in account."""
    return {"environments": list_sessions(_owner(request))}


@router.post("/environments", status_code=status.HTTP_201_CREATED)
async def create_environment(payload: EnvironmentCreateRequest, request: Request):
    name = payload.name.strip()
    session_id = create_session({"environment_name": name}, owner_email=_owner(request))
    return {"session_id": session_id, "name": name, "status": "created"}
