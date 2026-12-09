"""Typed errors for ingestion planning, span fetching and volume building.

Messages carry counts, byte counts, status codes, entry positions within a study, DICOM tag
keywords and transfer syntax UIDs only, never study keys, file names, the archive URL, study,
series or instance UIDs or other identifiers.
"""


class IngestError(Exception):
    """Base class for every ingestion error."""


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


class RangeResponseError(IngestError):
    """A range request got a non-206 response, a mismatching Content-Range or an unusable reply.

    Never retried.
    """


class ShortBodyError(IngestError):
    """A range response body is shorter than its Content-Range length. Retried."""


class RetriesExhaustedError(IngestError):
    """A range request failed with a retryable error on every attempt."""


class LocalHeaderError(IngestError):
    """A local header has a wrong signature, filename or method, or lies outside the span.

    Also raised when an entry's data or data descriptor lies outside the fetched span.
    """


class CrcMismatchError(IngestError):
    """The CRC32 of an entry's data does not match the CRC recorded in the archive."""


class InflatedSizeError(IngestError):
    """An entry does not inflate to a complete stream of the size recorded in the index."""


class DicomParseError(IngestError):
    """An entry is not parseable as DICOM, or a required tag is missing or invalid."""


class UnsupportedPixelEncodingError(IngestError):
    """A slice's pixel encoding cannot be decoded into the expected stored values.

    Raised for an unsupported transfer syntax, photometric interpretation, samples per pixel, bits
    or pixel representation, when no decoder works or decoding fails, and when the decoded array
    has the wrong shape or dtype.
    """


class InconsistentSliceGeometryError(IngestError):
    """The slices of a study do not form one volume.

    Raised when slices disagree on shape, orientation, pixel spacing, bits, pixel representation
    or transfer syntax, when two slices share a position, and when there are fewer than 2 slices.
    """


class UnsupportedOrientationError(IngestError):
    """The slices are neither standard axial nor axial rotated by 180 degrees in-plane."""


class HuRangeError(IngestError):
    """Rescaled Hounsfield units fall outside the int16 range."""


class ContractViolationError(IngestError):
    """Worker output breaks the store contract: shape, dtype or spec hash."""
