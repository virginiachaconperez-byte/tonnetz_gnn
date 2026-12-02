"""Readable error messages for the command-line scripts."""


def error_message(error: Exception) -> str:
    """Show file paths as written; str(OSError) doubles Windows backslashes."""
    if isinstance(error, OSError) and error.filename is not None:
        return f"{error.strerror}: {error.filename}"
    return str(error)
