"""Errors that both models raise."""


class ModelUnavailable(Exception):
    """No model file can run: a missing, empty or broken file, or every device failed."""
