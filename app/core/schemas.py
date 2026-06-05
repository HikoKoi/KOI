import math
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


class PaginatedMeta(BaseModel):
    page: int
    page_size: int
    total: int
    total_pages: int


class CursorMeta(BaseModel):
    has_more: bool
    next_cursor: str | None = None


class ErrorDetail(BaseModel):
    code: str
    details: list[dict[str, Any]] | None = None


class APIResponse(BaseModel, Generic[T]):
    success: bool = True
    message: str = "OK"
    data: T | None = None
    meta: PaginatedMeta | CursorMeta | None = None
    error: ErrorDetail | None = None


class ErrorResponse(BaseModel):
    success: bool = False
    message: str
    error: ErrorDetail


def success(
    data: Any = None,
    message: str = "OK",
    meta: PaginatedMeta | CursorMeta | None = None,
) -> dict:
    return {"success": True, "message": message, "data": data, "meta": meta}


def paginated(
    data: list,
    total: int,
    page: int,
    page_size: int,
    message: str = "OK",
) -> dict:
    total_pages = math.ceil(total / page_size) if page_size > 0 else 0
    return success(
        data=data,
        message=message,
        meta=PaginatedMeta(
            page=page,
            page_size=page_size,
            total=total,
            total_pages=total_pages,
        ),
    )


def cursor_paginated(
    data: list,
    has_more: bool,
    next_cursor: str | None = None,
    message: str = "OK",
) -> dict:
    return success(
        data=data,
        message=message,
        meta=CursorMeta(has_more=has_more, next_cursor=next_cursor),
    )


def error_response(message: str, code: str, details: list[dict] | None = None) -> dict:
    return {
        "success": False,
        "message": message,
        "error": {"code": code, "details": details},
    }
