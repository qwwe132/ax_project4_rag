
class SharedException(Exception):

    def __init__(self, status_code: int, message: str | None = None):
        super().__init__(message)

        self.status_code = status_code
        self.message = message


class NotFoundException(SharedException):
    def __init__(self, message: str | None = None):
        super().__init__(404, message)


class BadRequestException(SharedException):
    def __init__(self, message: str | None = None):
        super().__init__(400, message)