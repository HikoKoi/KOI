from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import UnauthorizedError
from app.core.schemas import APIResponse, success
from app.database import get_db
from app.modules.auth.dependencies import get_current_user
from app.modules.auth.schemas import LoginRequest, TokenResponse, UserResponse, UpdateProfileRequest
from app.modules.auth.service import (
    create_access_token,
    get_password_hash,
    verify_password,
)
from app.modules.user.models import User

router = APIRouter()


@router.post(
    "/login",
    response_model=APIResponse[TokenResponse],
    summary="Login or Auto-Register",
    description=(
        "Logs in an existing user if password matches. "
        "If user does not exist, automatically registers them with the provided password."
    ),
)
async def login(
    body: LoginRequest,
    session: AsyncSession = Depends(get_db),
):
    email = body.email.lower().strip()
    result = await session.execute(select(User).where(User.email == email))
    user = result.scalar_one_or_none()

    if not user:
        # Auto register new user with empty name
        hashed_password = get_password_hash(body.password)
        user = User(
            email=email,
            hashed_password=hashed_password,
            full_name=None,
        )
        session.add(user)
        await session.commit()
        await session.refresh(user)
        message = "Account created and logged in successfully"
    else:
        # Verify credentials
        if not verify_password(body.password, user.hashed_password):
            raise UnauthorizedError("Incorrect password for this email")
        message = "Logged in successfully"

    # Generate JWT
    token = create_access_token(data={"sub": str(user.id)})
    return success(
        data=TokenResponse(access_token=token).model_dump(),
        message=message,
    )


@router.get(
    "/me",
    response_model=APIResponse[UserResponse],
    summary="Get current user details",
)
async def get_me(
    current_user: User = Depends(get_current_user),
):
    return success(data=UserResponse.model_validate(current_user).model_dump())


@router.put(
    "/profile",
    response_model=APIResponse[UserResponse],
    summary="Update user profile name or password",
)
async def update_profile(
    body: UpdateProfileRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    if body.full_name is not None:
        current_user.full_name = body.full_name.strip() or None
    if body.password is not None:
        current_user.hashed_password = get_password_hash(body.password)
        
    session.add(current_user)
    await session.commit()
    await session.refresh(current_user)
    return success(
        data=UserResponse.model_validate(current_user).model_dump(),
        message="Profile updated successfully",
    )
