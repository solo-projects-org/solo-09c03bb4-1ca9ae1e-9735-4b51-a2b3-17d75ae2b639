"""Robust, streaming ``multipart/form-data`` parser for the NV12 service.

The endpoint historically used Starlette's ``request.form()`` (python-multipart).
That parser rejects two kinds of archival-replay traffic called out in the
incident:

1. **MIME preamble** -- arbitrary text before the first boundary delimiter
   line.  python-multipart only skips leading bare CR/LF and then requires the
   very first byte to start ``--<boundary>``, so a preamble makes it raise
   ``Expected boundary character ...``.
2. **Transport padding on delimiter lines** -- spaces/tabs after
   ``--<boundary>`` (on the first line or between parts) make it raise
   ``Did not find CR at end of boundary``.

The parser here is a small incremental state machine with a **bounded**
delimiter scanner:

* Payload scanning searches for the pre-boundary line break plus
  ``"--" <boundary>`` (marker ``LF "--" <boundary>``; the optional preceding
  CR of CRLF framing is trimmed from the payload at match time).  The scanner
  keeps a hold-back overlap of at most ``len(marker) - 1`` bytes, so its
  retained buffer stays O(boundary) regardless of plane length -- delimiter
  recognition peak memory does not grow with the plane.
* Bytes that only match a *prefix* of the marker are held in that overlap and
  are emitted verbatim as soon as the match fails (or at end of stream).
  Nothing is dropped or duplicated.
* Chunk cuts may happen anywhere (inside the marker, its line break, the
  boundary, the ``--`` close, OWS or header lines); state is persisted between
  ``feed()`` calls.
* Delimiter suffix parsing tolerates ``--`` close markers, spaces/tabs
  (RFC 2046 transport padding) and CRLF as well as bare-LF line endings.

The module is framework-free on purpose: :class:`MultipartDecoder` is fed raw
byte chunks and can be unit-tested with arbitrary chunk sequences; the async
helper :func:`parse_multipart_chunks` drives it from an ASGI stream.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import AsyncIterator

__all__ = [
    "MultipartParseError",
    "Part",
    "StreamingMarkerFinder",
    "MultipartDecoder",
    "extract_boundary",
    "parse_multipart_body",
    "parse_multipart_body_chunked",
    "parse_multipart_chunks",
]


class MultipartParseError(ValueError):
    """The multipart body is malformed or incomplete."""


@dataclass
class Part:
    """One decoded multipart part.

    ``data`` accumulates the exact part payload bytes (no framing CRLF is
    stripped from binary content).
    """

    name: str | None = None
    filename: str | None = None
    content_type: str | None = None
    data: bytearray = field(default_factory=bytearray)

    @property
    def payload(self) -> bytes:
        return bytes(self.data)


# ---------------------------------------------------------------------------
# Content-Type / header helpers
# ---------------------------------------------------------------------------

_BOUNDARY_PARAM_RE = re.compile(
    rb"""(?:^|;)\s*boundary\s*=\s*(?:"([^"]*)"|'([^']*)'|([^;'\s]+))""",
    re.IGNORECASE,
)


def extract_boundary(content_type: str | bytes) -> bytes:
    """Extract the ``boundary`` parameter from a multipart Content-Type.

    Handles quoted (double/single) and bare values and surrounding whitespace.
    The boundary is returned as raw bytes (multipart boundaries are ASCII).
    """
    if isinstance(content_type, str):
        raw = content_type.encode("latin-1", errors="replace")
    else:
        raw = bytes(content_type)

    match = _BOUNDARY_PARAM_RE.search(raw)
    if match is None:
        raise MultipartParseError(
            "Content-Type 中缺少 multipart boundary 参数"
        )
    boundary = next((group for group in match.groups() if group is not None), b"")
    if not boundary:
        raise MultipartParseError("Content-Type 的 boundary 参数为空")
    return boundary


_DISPOSITION_PARAM_RE_TEMPLATE = r"{key}\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^;]+))"


def _disposition_param(header_value: str, key: str) -> str | None:
    pattern = _DISPOSITION_PARAM_RE_TEMPLATE.format(key=re.escape(key))
    match = re.search(pattern, header_value, re.IGNORECASE)
    if match is None:
        return None
    value = next((group for group in match.groups() if group is not None), "")
    return value.strip() or None


def _parse_header_block(block: bytes) -> tuple[str | None, str | None, str | None]:
    """Parse a finished part-header block.

    Returns ``(field_name, filename, content_type)``; unknown headers are
    ignored.  Line splitting tolerates CRLF and LF.
    """
    field_name: str | None = None
    filename: str | None = None
    content_type: str | None = None

    for line in re.split(rb"\r\n|\n", block):
        if not line or b":" not in line:
            continue
        field, value = line.split(b":", 1)
        field_lc = field.strip().lower()
        value = value.strip()
        if field_lc == b"content-type":
            content_type = value.split(b";", 1)[0].strip().decode("latin-1") or None
        elif field_lc == b"content-disposition":
            text = value.decode("latin-1", errors="replace")
            field_name = _disposition_param(text, "name")
            filename = _disposition_param(text, "filename")
            if filename is None:
                # RFC 5987 form: filename*=utf-8''%E2%80%A6 (rare for the
                # replay packages; decode percent-encoding best effort).
                star = re.search(
                    r"filename\*\s*=\s*[^']*'[^']*'([^;]+)",
                    text,
                    re.IGNORECASE,
                )
                if star:
                    from urllib.parse import unquote

                    filename = unquote(star.group(1).strip())
    return field_name, filename, content_type


# ---------------------------------------------------------------------------
# Bounded streaming marker search
# ---------------------------------------------------------------------------


class StreamingMarkerFinder:
    """Incremental exact-marker search with a bounded overlap buffer.

    Feed arbitrary chunks and consume the returned events:

    * ``("data", bytes)`` -- bytes that are now definitively not the start of
      a marker prefix (safe to deliver as payload / discard as preamble).
    * ``("marker", bytes)`` -- the full marker was found; the attached bytes
      are the portion of the current combined buffer *after* the marker
      (possibly empty; more may arrive in later chunks of the surrounding
      protocol).

    When no marker is present, at most ``len(marker) - 1`` trailing bytes are
    retained as overlap (they may be a marker prefix split across chunks).
    Hence the finder's own retained memory is O(len(marker)) and never grows
    with the total stream length.  A marker-prefix sequence that never
    completes is released as ``data`` (or via :meth:`flush`) verbatim.
    """

    def __init__(self, marker: bytes):
        if not marker:
            raise ValueError("marker must not be empty")
        self.marker = marker
        self._keep = len(marker) - 1
        self._overlap = b""
        self.found = False

    def feed(self, chunk: bytes | bytearray | memoryview) -> list[tuple[str, bytes]]:
        data = bytes(chunk)
        buf = self._overlap + data
        self._overlap = b""

        index = buf.find(self.marker)
        if index >= 0:
            events: list[tuple[str, bytes]] = []
            if index > 0:
                events.append(("data", buf[:index]))
            events.append(("marker", buf[index + len(self.marker) :]))
            self.found = True
            return events

        if len(buf) > self._keep:
            cut = len(buf) - self._keep
            events = [("data", buf[:cut])]
            self._overlap = bytes(buf[cut:])
            return events
        self._overlap = bytes(buf)
        return []

    def flush(self) -> bytes:
        """End of stream: release any retained overlap as ordinary bytes."""
        tail = self._overlap
        self._overlap = b""
        return tail


# ---------------------------------------------------------------------------
# Incremental multipart decoder
# ---------------------------------------------------------------------------

# Parser states.
_STATE_PREAMBLE = "preamble"
_STATE_DELIM = "delim"
_STATE_HEADERS = "headers"
_STATE_CONTENT = "content"
_STATE_DONE = "done"

# Delimiter-line suffix sub-states (bytes immediately after "--<boundary>").
_DS_START = 0
_DS_CLOSE_SECOND_DASH = 1  # saw the first '-' of the closing "--"
_DS_OWS = 2                # skipping spaces/tabs (transport padding)
_DS_CR = 3                 # saw CR, expecting LF

_SPACE_TAB = frozenset((0x20, 0x09))


class MultipartDecoder:
    """Streaming multipart/form-data decoder.

    Usage::

        decoder = MultipartDecoder(b"my-boundary")
        for chunk in chunks:
            decoder.feed(chunk)
        decoder.finish()
        for part in decoder.parts:
            ...

    ``feed`` may be called with chunks of any size and at any cut position.
    The decoder stores decoded part payloads in :attr:`parts` (the service
    needs the complete planes for the native call); its *framing* buffers are
    bounded by the boundary/header sizes.
    """

    def __init__(self, boundary: bytes, *, max_header_bytes: int = 1 << 16):
        if not boundary:
            raise MultipartParseError("boundary 不能为空")
        self.boundary = bytes(boundary)
        self.dash_boundary = b"--" + self.boundary
        # Marker used while scanning part payloads: the LF that terminates the
        # line break immediately before the dash-boundary (RFC 2046
        # ``delimiter := CRLF dash-boundary``; a bare-LF producer is accepted
        # too).  The LF is framing and is never payload; when the preceding
        # byte is CR (CRLF framing) it is trimmed from the accumulated part
        # data at match time, which is exact regardless of chunk cuts.
        self.content_marker = b"\n" + self.dash_boundary

        self.max_header_bytes = max_header_bytes

        self._state = _STATE_PREAMBLE
        self._preamble_finder = StreamingMarkerFinder(self.dash_boundary)
        self._content_finder: StreamingMarkerFinder | None = None

        self.parts: list[Part] = []
        self._part: Part | None = None

        self._header_buf = bytearray()
        self._ds = _DS_START
        self._close_delimiter = False
        # Line-ending convention observed on delimiter lines: True = CRLF,
        # False = bare LF, None = not observed yet.  Used to decide whether
        # the CR immediately before a content marker is framing (CRLF) or a
        # genuine payload byte (LF-only framing whose part ends in CR).
        self._frame_crlf: bool | None = None
        self.finished = False

    # -- public API ---------------------------------------------------------

    def feed(self, chunk: bytes | bytearray | memoryview) -> None:
        if self._state == _STATE_DONE or chunk is None:
            return
        pending = bytes(chunk)
        # Route bytes through the state machine.  Search states use the
        # bounded finder; byte-oriented states consume the buffer and may
        # transition into a search state mid-chunk, in which case the
        # unconsumed suffix is routed there.
        while pending:
            state = self._state
            if state in (_STATE_PREAMBLE, _STATE_CONTENT):
                pending = self._feed_search_state(pending)
            else:
                pending = self._feed_byte_state(pending)

    def finish(self) -> None:
        """Signal end of the request body; validate completeness."""
        if self._state == _STATE_DONE:
            self.finished = True
            return

        if self._state == _STATE_PREAMBLE:
            tail = self._preamble_finder.flush()
            if tail:
                # The retained tail is just preamble text; discard.
                pass
            raise MultipartParseError(
                "multipart 报文缺少首个边界分隔符 '--"
                + self.boundary.decode("latin-1", errors="replace")
                + "'"
            )

        if self._state == _STATE_CONTENT and self._content_finder is not None:
            # EOF inside a part: any overlap still held by the finder is
            # ordinary payload bytes; append them so a truncated-but-length
            # checked batch fails later with PLANE_LENGTH_MISMATCH rather than
            # silently losing bytes.
            tail = self._content_finder.flush()
            if tail and self._part is not None:
                self._part.data.extend(tail)
            raise MultipartParseError(
                "multipart 报文不完整：缺少部件间/结束边界分隔符（连接可能被截断）"
            )

        if self._state == _STATE_DELIM and self._close_delimiter and self._ds in (
            _DS_OWS,
            _DS_CR,
        ):
            # Lenient accept: closing "--<boundary>--" was seen, possibly
            # followed by OWS / a dangling CR but no final LF.
            self._state = _STATE_DONE
            self.finished = True
            self._part = None
            return

        raise MultipartParseError(
            "multipart 报文在分隔行或部件头部中途结束，报文不完整"
        )

    # -- search states (bounded marker scan) --------------------------------

    def _feed_search_state(self, pending: bytes) -> bytes:
        if self._state == _STATE_PREAMBLE:
            finder = self._preamble_finder
        else:
            assert self._content_finder is not None
            finder = self._content_finder

        events = finder.feed(pending)
        for kind, payload in events:
            if kind == "data":
                if self._state == _STATE_CONTENT and self._part is not None:
                    self._part.data.extend(payload)
                # In PREAMBLE the data bytes are MIME preamble: discarded.
            else:  # "marker"
                if self._state == _STATE_CONTENT and self._part is not None:
                    # The marker begins with the LF that terminates the
                    # pre-boundary line break.  Under CRLF framing the
                    # preceding CR is framing and was delivered as payload;
                    # remove exactly that one CR.  Under bare-LF framing there
                    # is no framing CR, so a payload trailing CR is kept.
                    # When the convention is not yet known, assume CRLF
                    # (the multipart standard and all replay producers here).
                    if (self._frame_crlf is not False and self._part.data
                            and self._part.data[-1] == 0x0D):
                        self._part.data.pop()
                # Marker matched.  Transition to delimiter-suffix parsing and
                # re-process the bytes following the marker.
                self._enter_delimiter_state()
                return payload
        # No marker in this push: finder keeps its bounded overlap; nothing
        # remains to route.
        return b""

    def _enter_delimiter_state(self) -> None:
        self._state = _STATE_DELIM
        self._ds = _DS_START
        self._close_delimiter = False

    # -- byte-oriented states (delimiter suffix / headers) -----------------

    def _feed_byte_state(self, data: bytes) -> bytes:
        pos = 0
        n = len(data)
        while pos < n:
            state = self._state
            if state == _STATE_DELIM:
                pos = self._step_delimiter_suffix(data, pos)
            elif state == _STATE_HEADERS:
                pos = self._step_headers(data, pos)
            elif state == _STATE_DONE:
                return b""
            else:  # pragma: no cover - routed by caller
                return data[pos:]
        return b""

    def _step_delimiter_suffix(self, buf: bytes, pos: int) -> int:
        c = buf[pos]
        ds = self._ds

        if ds == _DS_START:
            if c == 0x2D:  # '-' : possible closing "--"
                self._ds = _DS_CLOSE_SECOND_DASH
            elif c in _SPACE_TAB:
                # RFC 2046 transport padding after the boundary.
                self._ds = _DS_OWS
            elif c == 0x0D:  # CR of CRLF
                self._ds = _DS_CR
            elif c == 0x0A:  # tolerate bare LF line ending
                self._frame_crlf = False
                self._complete_delimiter(close=self._close_delimiter)
            else:
                raise MultipartParseError(
                    f"分隔行边界 '--{self.boundary.decode('latin-1', 'replace')}' "
                    f"之后出现非法字节 0x{c:02x}（只允许 '--' 结束标记、"
                    "空格/制表符填充或行结束符）"
                )

        elif ds == _DS_CLOSE_SECOND_DASH:
            if c == 0x2D:  # second '-' confirms the close delimiter
                self._close_delimiter = True
                self._ds = _DS_OWS
            else:
                raise MultipartParseError(
                    "结束分隔符应为 '--<boundary>--'：边界后的第二个 '-' 缺失"
                )

        elif ds == _DS_OWS:
            if c in _SPACE_TAB:
                pass  # consume transport padding
            elif c == 0x0D:
                self._ds = _DS_CR
            elif c == 0x0A:
                self._frame_crlf = False
                self._complete_delimiter(close=self._close_delimiter)
            else:
                raise MultipartParseError(
                    f"分隔行填充空白后出现非法字节 0x{c:02x}（行尾只允许空格/制表符）"
                )

        elif ds == _DS_CR:
            if c == 0x0A:
                self._frame_crlf = True
                self._complete_delimiter(close=self._close_delimiter)
            else:
                raise MultipartParseError("分隔行行结束符 CR 之后必须是 LF")

        return pos + 1

    def _step_headers(self, buf: bytes, pos: int) -> int:
        self._header_buf.append(buf[pos])
        if len(self._header_buf) > self.max_header_bytes:
            raise MultipartParseError(
                f"部件头部超过 {self.max_header_bytes} 字节上限"
            )
        header_bytes = bytes(self._header_buf)
        if header_bytes.endswith(b"\r\n\r\n") or header_bytes.endswith(b"\n\n"):
            name, filename, content_type = _parse_header_block(header_bytes)
            if self._part is None:  # pragma: no cover - defensive
                raise MultipartParseError("内部错误：头部不属于任何部件")
            self._part.name = name
            self._part.filename = filename
            self._part.content_type = content_type
            self._header_buf.clear()
            self._state = _STATE_CONTENT
            self._content_finder = StreamingMarkerFinder(self.content_marker)
        return pos + 1

    def _complete_delimiter(self, close: bool) -> None:
        if close:
            self._state = _STATE_DONE
            self.finished = True
            self._part = None
            self._content_finder = None
            return
        part = Part()
        self.parts.append(part)
        self._part = part
        self._header_buf = bytearray()
        self._content_finder = None
        self._state = _STATE_HEADERS


# ---------------------------------------------------------------------------
# Convenience drivers
# ---------------------------------------------------------------------------


def parse_multipart_body(body: bytes, content_type: str | bytes) -> list[Part]:
    """Parse a complete multipart body delivered as one bytes object."""
    boundary = extract_boundary(content_type)
    decoder = MultipartDecoder(boundary)
    decoder.feed(bytes(body))
    decoder.finish()
    return decoder.parts


def parse_multipart_body_chunked(
    body: bytes, content_type: str | bytes, chunk_size: int
) -> list[Part]:
    """Parse a complete body fed in fixed-size chunks (test helper)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    boundary = extract_boundary(content_type)
    decoder = MultipartDecoder(boundary)
    for start in range(0, len(body), chunk_size):
        decoder.feed(body[start : start + chunk_size])
    decoder.finish()
    return decoder.parts


async def parse_multipart_chunks(
    boundary: bytes, chunks: AsyncIterator[bytes]
) -> list[Part]:
    """Drive :class:`MultipartDecoder` from an async byte-chunk stream."""
    decoder = MultipartDecoder(boundary)
    async for chunk in chunks:
        if chunk:
            decoder.feed(chunk)
    decoder.finish()
    return decoder.parts
