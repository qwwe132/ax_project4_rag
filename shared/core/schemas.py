from pydantic import BaseModel



class APIResponse[T](BaseModel):
    success: bool
    data: T | None
    message: str | None

    @classmethod
    def ok(cls, data: T, message: str | None = None):
        return cls(success=True, data=data, message=message)

    @classmethod
    def fail(cls, message: str | None = None):
        return cls(success=False, data=None, message=message)