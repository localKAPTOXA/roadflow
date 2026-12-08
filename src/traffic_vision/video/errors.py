class VideoError(Exception):
    """Stable error code, safe to store without native decoder stderr."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
