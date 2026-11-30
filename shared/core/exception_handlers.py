from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from shared.core.exceptions import SharedException
from shared.core.logger import get_logger
from shared.core.schemas import APIResponse


logger = get_logger(__name__)


def register_exception_handlers(app: FastAPI):
    @app.exception_handler(SharedException)
    async def handle_shared_exception(request: Request, exc: SharedException):
        return JSONResponse(status_code=exc.status_code, content=APIResponse.fail(exc.message).model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_exception(request: Request, exc: RequestValidationError):
        messages = []
        for error in exc.errors():
            field = ".".join(str(part) for part in error["loc"])
            messages.append(f"{field}: {error['msg']}")
        return JSONResponse(status_code=422, content=APIResponse.fail(" / ".join(messages)).model_dump())

    @app.exception_handler(Exception)
    async def handle_exception(request: Request, exc: Exception):
        logger.error("서버 오류", exc_info=exc)
        return JSONResponse(status_code=500, content=APIResponse.fail("서버 오류가 발생했습니다.").model_dump())
