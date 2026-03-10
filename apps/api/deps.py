from typing import Annotated
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from core.database import get_db
from core.security import decode_jwt_token
from models.user import User

security_scheme = HTTPBearer(auto_error=False)

DbSessionDep = Annotated[AsyncSession, Depends(get_db)]


async def get_current_user(
    db: DbSessionDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security_scheme)]
) -> User:
    if not credentials or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token authorization",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    payload = decode_jwt_token(credentials.credentials)
    user_id = payload.get("sub") or payload.get("id") or payload.get("email")
    email = payload.get("email") or str(user_id)
    name = payload.get("name") or email.split("@")[0]
    
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token claims: subject not found",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Fetch user from DB, or auto-provision on valid token (NextAuth sync)
    stmt = select(User).where((User.id == str(user_id)) | (User.email == str(email)))
    result = await db.execute(stmt)
    user = result.scalar_one_or_none()

    if user is None:
        user = User(
            id=str(user_id),
            email=str(email),
            name=str(name),
            avatar_url=payload.get("picture") or payload.get("image"),
            provider=payload.get("provider", "google"),
            storage_used_bytes=0,
            storage_quota_bytes=524_288_000,
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)

    return user


CurrentUserDep = Annotated[User, Depends(get_current_user)]
