from fastapi import APIRouter
from deps import CurrentUserDep
from schemas.auth import UserResponse
from core.security import create_access_token

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/me", response_model=UserResponse)
async def get_me(current_user: CurrentUserDep) -> UserResponse:
    return UserResponse.model_validate(current_user)


@router.get("/dev-token")
async def get_dev_token(email: str = "dev@vortex.local", name: str = "Dev User") -> dict[str, str]:
    """Development helper to generate a valid test JWT token"""
    token = create_access_token(
        subject=email,
        extra_claims={"email": email, "name": name, "provider": "developer"}
    )
    return {"access_token": token, "token_type": "bearer"}
