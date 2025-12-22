"""Router for wiki search."""
from fastapi import APIRouter, HTTPException, Depends

api_router = APIRouter(prefix="/ml", tags=["ml"])
