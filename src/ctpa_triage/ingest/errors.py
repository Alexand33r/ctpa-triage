"""Typed errors for ingestion planning.

Messages carry counts only, never study keys or other identifiers.
"""


class IngestError(Exception):
    """Base class for every ingestion planning error."""


class UnsupportedCompressionError(IngestError):
    """An archive entry uses a compression method other than stored or deflate."""


class NonContiguousStudyError(IngestError):
    """A study's entries are not contiguous in global offset order."""


class InconsistentLabelsError(IngestError):
    """A study-level label varies between the images of one study."""


class ConflictingLabelsError(IngestError):
    """A study is labelled both negative and indeterminate."""


class StudySetMismatchError(IngestError):
    """The archive index and the label file describe different sets of studies."""


class InsufficientCandidatesError(IngestError):
    """A selection cell has fewer candidate studies than its quota."""
