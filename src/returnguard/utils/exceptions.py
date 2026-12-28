import sys
from typing import Optional


class ReturnGuardException(Exception):
    """Custom exception class that captures file name, line number, and detailed error context."""

    def __init__(self, error_message: str, error_detail: Optional[object] = None) -> None:
        super().__init__(error_message)
        self.error_message = self._build_detailed_message(error_message, error_detail)

    @staticmethod
    def _build_detailed_message(error_message: str, error_detail: Optional[object] = None) -> str:
        if error_detail is not None and hasattr(error_detail, "exc_info"):
            _, _, exc_tb = error_detail.exc_info()
            if exc_tb is not None:
                file_name = exc_tb.tb_frame.f_code.co_filename
                line_number = exc_tb.tb_lineno
                return f"Error occurred in script [{file_name}] at line [{line_number}]: {error_message}"
        return f"ReturnGuardException: {error_message}"

    def __str__(self) -> str:
        return self.error_message
