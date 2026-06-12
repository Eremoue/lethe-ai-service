"""Domain exceptions for the AI service pipeline."""

from __future__ import annotations


class PipelineError(Exception):
    """Base class for pipeline failures."""


class UnsupportedFormatError(PipelineError):
    """The input file's MIME type is not supported."""


class ExtractionError(PipelineError):
    """Text/coordinate extraction from the file failed."""


class RedactionError(PipelineError):
    """Applying redactions to the file failed."""


class EncryptedDocumentError(UnsupportedFormatError):
    """The document is password-protected or encrypted."""
