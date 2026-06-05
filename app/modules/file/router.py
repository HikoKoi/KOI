import uuid
from fastapi import APIRouter, BackgroundTasks, Depends, File, UploadFile

from app.core.schemas import APIResponse, success
from app.database import get_db
from app.modules.auth.dependencies import get_current_user
from app.modules.file.schemas import FileResponse
from app.modules.file.service import delete_user_file, get_user_files, save_user_file, get_user_file_content
from app.modules.user.models import User
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter()


@router.post(
    "/upload",
    response_model=APIResponse[FileResponse],
    summary="Upload a document file",
    description="Upload a PDF, DOCX, or TXT file. The file is saved locally and parsed in a background task.",
)
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    # Read raw bytes
    file_bytes = await file.read()

    db_file = await save_user_file(
        session=session,
        user_id=user.id,
        filename=file.filename,
        content_type=file.content_type,
        data=file_bytes,
        background_tasks=background_tasks,
    )

    return success(
        data=FileResponse.model_validate(db_file).model_dump(),
        message="File uploaded and queued for processing",
    )


@router.get(
    "",
    response_model=APIResponse[list[FileResponse]],
    summary="List all uploaded files",
)
async def list_files(
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    files = await get_user_files(session, user.id)
    return success(data=[FileResponse.model_validate(f).model_dump() for f in files])


@router.delete(
    "/{file_id}",
    response_model=APIResponse[None],
    summary="Delete an uploaded file",
    description="Deletes the file metadata, local file storage, and associated vector memory chunks.",
)
async def delete_file(
    file_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    await delete_user_file(session, file_id, user.id)
    return success(message="File and associated memories deleted successfully")


@router.get(
    "/{file_id}/content",
    response_model=APIResponse[str],
    summary="Get the extracted text of an uploaded file",
)
async def get_file_content(
    file_id: uuid.UUID,
    user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
):
    content = await get_user_file_content(session, file_id, user.id)
    return success(data=content)
