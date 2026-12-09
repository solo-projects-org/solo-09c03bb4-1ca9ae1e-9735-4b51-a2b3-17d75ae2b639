# -*- coding: utf-8 -*-
"""Regression tests for robust multipart replay parsing.

These cover the replay-archive incident:

* multipart bodies carrying a MIME preamble before the first boundary line
  are accepted;
* spaces/tabs (RFC 2046 transport padding) at the end of the first,
  inter-part and closing delimiter lines are accepted;
* a complete body works no matter how it is chunked (including one-byte ASGI
  receive chunks and arbitrary cut points);
* plane bytes that only match a *prefix* of the delimiter are preserved
  verbatim;
* the delimiter scanner's retained overlap is bounded by the boundary size,
  not by the plane length;
* multipart tensors are byte-for-byte identical to the same JSON batch and
  ``workpiece_ids`` follow crop request order;
* missing planes or length mismatches reject the whole batch with HTTP 400
  and no tensor.
"""
from __future__ import annotations

import asyncio
import base64
import json
import random

import pytest

from app.main import app
from app.multipart import (
    MultipartDecoder,
    MultipartParseError,
    StreamingMarkerFinder,
    parse_multipart_body_chunked,
)

BOUNDARY = "robust-boundary-256c04fa"
B = BOUNDARY.encode("ascii")
CT = f"multipart/form-data; boundary={BOUNDARY}"
DASH = b"--" + B


# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------


def _planes_with_prefix_attack(seed: int = 20261209):
    """64x64 NV12 planes filled deterministically and sprinkled with every
    strict prefix of the delimiter markers (followed by a break byte)."""
    w = h = 64
    y = bytearray(random.Random(seed).randbytes(h * 64))
    uv = bytearray(random.Random(seed + 1).randbytes((h // 2) * 64))

    markers = (DASH, b"\n" + DASH, b"\r\n" + DASH)
    strict_prefixes = sorted(
        {pat[:k] for pat in markers for k in range(1, len(pat))}, key=len
    )
    rng = random.Random(seed + 2)
    for buf in (y, uv):
        for prefix in strict_prefixes:
            if len(prefix) + 2 >= len(buf):
                continue
            pos = rng.randrange(0, len(buf) - len(prefix) - 2)
            buf[pos:pos + len(prefix)] = prefix
            buf[pos + len(prefix)] = 0xFF  # guarantee no full marker forms
        # Purge any accidental full boundary occurrence (multipart requires the
        # boundary to be unique); the same bytes drive the JSON reference.
        while DASH in bytes(buf):
            idx = bytes(buf).find(DASH)
            buf[idx] = 0x00
    return bytes(y), bytes(uv), w, h


def _meta(w: int, h: int, y_name: str = "f1", uv_name: str = "f1"):
    return {
        "frames": [{
            "frame_id": "f1", "width": w, "height": h,
            "y_stride": w if w % 64 == 0 else w + (64 - w % 64),
            "uv_stride": w if w % 64 == 0 else w + (64 - w % 64),
        }],
        "crops": [
            {"frame_id": "f1", "workpiece_id": "WP-FIRST",
             "x": 0, "y": 0, "width": 32, "height": 32},
            {"frame_id": "f1", "workpiece_id": "WP-SECOND",
             "x": 1, "y": 2, "width": 32, "height": 32},
        ],
    }


def build_raw_multipart(
    meta: dict,
    y: bytes,
    uv: bytes,
    *,
    boundary: bytes = B,
    preamble: bytes = b"",
    first_trail: bytes = b"",
    mid_trail: bytes = b"",
    close_trail: bytes = b"",
    eol: bytes = b"\r\n",
    include_meta: bool = True,
    include_y: bool = True,
    include_uv: bool = True,
    y_field: str | None = None,
    uv_field: str | None = None,
    y_filename: str | None = "f1.y",
    uv_filename: str | None = "f1.uv",
):
    """Assemble a raw multipart body with fine-grained delimiter quirks."""
    dash = b"--" + boundary

    def part(field: str, filename: str | None, ctype: str, data: bytes,
             trail: bytes) -> bytes:
        disp = b'Content-Disposition: form-data; name="' + field.encode() + b'"'
        if filename is not None:
            disp += b'; filename="' + filename.encode() + b'"'
        return (
            dash + trail + eol
            + disp + eol
            + b"Content-Type: " + ctype.encode() + eol
            + eol
            + data + eol
        )

    body = preamble
    if include_meta:
        body += part("meta", None, "application/json",
                     json.dumps(meta).encode("utf-8"), first_trail)
    if include_y:
        body += part(y_field or "f1.y", y_filename, "application/octet-stream",
                     y, mid_trail)
    if include_uv:
        body += part(uv_field or "f1.uv", uv_filename, "application/octet-stream",
                     uv, mid_trail)
    body += dash + b"--" + close_trail + eol
    return body


def json_reference(client, meta: dict, y: bytes, uv: bytes) -> dict:
    frame = meta["frames"][0]
    req = {
        "frames": [{
            "frame_id": frame["frame_id"], "width": frame["width"],
            "height": frame["height"], "y_stride": frame["y_stride"],
            "uv_stride": frame["uv_stride"],
            "y": base64.b64encode(y).decode(),
            "uv": base64.b64encode(uv).decode(),
        }],
        "crops": meta["crops"],
    }
    r = client.post("/v1/nv12/batch-crops", json=req)
    assert r.status_code == 200, r.text
    return r.json()


async def _asgi_post_raw(body: bytes, content_type: str, chunk_size: int | None):
    """Call the ASGI app directly with a ``receive`` that emits fixed chunks."""
    path = "/v1/nv12/batch-crops"
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": path,
        "raw_path": path.encode(), "query_string": b"",
        "headers": [(b"content-type", content_type.encode()),
                    (b"content-length", str(len(body)).encode())],
        "client": ("127.0.0.1", 1), "server": ("test", 8000),
    }
    chunks = [body] if chunk_size is None else [
        body[i:i + chunk_size] for i in range(0, len(body), chunk_size)
    ]
    index = {"i": 0}

    async def receive():
        i = index["i"]
        if i < len(chunks):
            index["i"] += 1
            return {"type": "http.request", "body": chunks[i],
                    "more_body": index["i"] < len(chunks)}
        return {"type": "http.request", "body": b"", "more_body": False}

    status = {"code": 0}
    out = {"body": b""}

    async def send(message):
        if message["type"] == "http.response.start":
            status["code"] = message["status"]
        elif message["type"] == "http.response.body":
            out["body"] += message.get("body", b"")

    await app(scope, receive, send)
    return status["code"], json.loads(out["body"])


def asgi_post_chunked(body: bytes, content_type: str, chunk_size: int):
    return asyncio.run(_asgi_post_raw(body, content_type, chunk_size))


# ---------------------------------------------------------------------------
# Parser-level unit tests
# ---------------------------------------------------------------------------


def test_decoder_roundtrips_all_chunkings_with_prefix_attack():
    y, uv, w, h = _planes_with_prefix_attack()
    meta = _meta(w, h)
    body = build_raw_multipart(
        meta, y, uv,
        preamble=b"Archive replay MIME preamble\r\n",
        first_trail=b"\t ", mid_trail=b"   ", close_trail=b"\t",
    )
    for chunk_size in (1, 2, 3, 5, 7, 13, 64, 4096, 1 << 20):
        parts = parse_multipart_body_chunked(body, CT, chunk_size)
        assert [p.name for p in parts] == ["meta", "f1.y", "f1.uv"]
        assert parts[1].payload == y
        assert parts[2].payload == uv
        assert json.loads(parts[0].payload) == meta


def test_random_cut_points_preserve_prefix_bytes():
    y, uv, w, h = _planes_with_prefix_attack(seed=7)
    body = build_raw_multipart(_meta(w, h), y, uv,
                               preamble=b"preamble\n", mid_trail=b" \t")
    rng = random.Random(4242)
    for _ in range(100):
        cuts = sorted({0, len(body)} | {
            rng.randrange(1, len(body)) for _ in range(rng.randrange(1, 10))})
        chunks = [body[cuts[i]:cuts[i + 1]] for i in range(len(cuts) - 1)]
        decoder = MultipartDecoder(B)
        for chunk in chunks:
            decoder.feed(chunk)
        decoder.finish()
        assert decoder.parts[1].payload == y
        assert decoder.parts[2].payload == uv


def test_trailing_cr_in_plane_is_payload_not_framing():
    """A plane ending in CR must survive: under LF-only framing the CR is
    content (no framing CR); under CRLF framing with a content trailing CRLF
    only the single framing CR is removed."""
    w = h = 64
    meta = _meta(w, h)
    uv = bytes((i * 3 + 1) & 0xFF for i in range((h // 2) * 64))

    # LF-only framing + Y payload whose final byte is CR.
    y_lf = bytes((i * 5 + 2) & 0xFF for i in range(h * 64 - 1)) + b"\r"
    body_lf = build_raw_multipart(meta, y_lf, uv, eol=b"\n")
    parts = parse_multipart_body_chunked(body_lf, CT, chunk_size=1)
    assert parts[1].payload == y_lf
    assert parts[2].payload == uv

    # CRLF framing + Y payload itself ending in CRLF (two CRLFs at the seam:
    # one belongs to content, one is the delimiter framing).
    y_crlf = bytes((i * 7 + 3) & 0xFF for i in range(h * 64 - 2)) + b"\r\n"
    body_crlf = build_raw_multipart(meta, y_crlf, uv, eol=b"\r\n")
    for cs in (1, 3, 64):
        parts = parse_multipart_body_chunked(body_crlf, CT, chunk_size=cs)
        assert parts[1].payload == y_crlf, cs
        assert parts[2].payload == uv, cs


def test_marker_scanner_overlap_is_bounded():
    marker = b"\n" + DASH  # same marker the content scanner uses
    finder = StreamingMarkerFinder(marker)
    stream = bytes((i * 31 + 7) & 0xFF for i in range(300_000))
    max_overlap = 0
    for i in range(0, len(stream), 1):  # worst case: one byte per feed
        finder.feed(stream[i:i + 1])
        max_overlap = max(max_overlap, len(finder._overlap))
    assert max_overlap <= len(marker) - 1


def test_marker_scanner_releases_partial_prefixes_verbatim():
    marker = b"\r\n" + DASH
    rng = random.Random(5)
    for _ in range(50):
        payload = bytearray(rng.randrange(256) for _ in range(rng.randrange(0, 2000)))
        # Sprinkle strict marker prefixes followed by a break byte.
        for k in range(1, len(marker)):
            if rng.random() < 0.5 and len(payload) > k + 2:
                pos = rng.randrange(0, len(payload) - k - 2)
                payload[pos:pos + k] = marker[:k]
                payload[pos + k] = 0xFF
        # Ensure no full marker is present (a real match would be a delimiter,
        # not payload); purge any accidental occurrence.
        while marker in bytes(payload):
            idx = bytes(payload).find(marker)
            payload[idx + len(marker) - 1] = 0x00
        payload = bytes(payload)

        finder = StreamingMarkerFinder(marker)
        emitted = bytearray()
        i = 0
        while i < len(payload):
            n = rng.choice((1, 2, 3, 7, 64))
            for kind, data in finder.feed(payload[i:i + n]):
                if kind == "data":
                    emitted.extend(data)
            i += n
        emitted.extend(finder.flush())
        assert bytes(emitted) == payload


def test_malformed_bodies_raise():
    y, uv, w, h = _planes_with_prefix_attack()
    good = build_raw_multipart(_meta(w, h), y, uv)
    with pytest.raises(MultipartParseError):
        parse_multipart_body_chunked(b"no boundary here at all", CT, 16)
    with pytest.raises(MultipartParseError):
        parse_multipart_body_chunked(good[: len(good) // 2], CT, 64)
    bad_suffix = good.replace(DASH + b"\r\n", DASH + b"X\r\n", 1)
    with pytest.raises(MultipartParseError):
        parse_multipart_body_chunked(bad_suffix, CT, 64)
    with pytest.raises(MultipartParseError):
        parse_multipart_body_chunked(good, b"multipart/form-data", 64)


# ---------------------------------------------------------------------------
# Endpoint-level tests
# ---------------------------------------------------------------------------


def test_preamble_and_trailing_ows_endpoint_byte_identical_to_json(client):
    y, uv, w, h = _planes_with_prefix_attack()
    meta = _meta(w, h)
    ref = json_reference(client, meta, y, uv)
    assert ref["workpiece_ids"] == ["WP-FIRST", "WP-SECOND"]

    variants = [
        build_raw_multipart(meta, y, uv, preamble=b"Such is the MIME preamble.\r\n"),
        build_raw_multipart(meta, y, uv, first_trail=b"   "),
        build_raw_multipart(meta, y, uv, mid_trail=b"\t\t"),
        build_raw_multipart(meta, y, uv, close_trail=b" \t "),
        build_raw_multipart(meta, y, uv,
                            preamble=b"archive replay\r\n\r\n",
                            first_trail=b" \t", mid_trail=b"\t ",
                            close_trail=b"   \t"),
    ]
    for body in variants:
        r = client.post("/v1/nv12/batch-crops", content=body,
                        headers={"Content-Type": CT})
        assert r.status_code == 200, r.text
        resp = r.json()
        assert resp["tensor_b64"] == ref["tensor_b64"]
        assert resp["workpiece_ids"] == ["WP-FIRST", "WP-SECOND"]
        assert resp["tensor_shape"] == [2, 3, 32, 32]


def test_chunked_endpoint_matches_json_for_every_chunk_size(client):
    y, uv, w, h = _planes_with_prefix_attack(seed=11)
    meta = _meta(w, h)
    ref = json_reference(client, meta, y, uv)
    body = build_raw_multipart(
        meta, y, uv,
        preamble=b"preamble with \x00 bytes\r\n",
        first_trail=b" ", mid_trail=b"\t", close_trail=b" \t")
    for chunk_size in (1, 2, 3, 4, 7, 8, 16, 31, 128, 4096):
        status, resp = asgi_post_chunked(body, CT, chunk_size)
        assert status == 200, (chunk_size, resp)
        assert resp["tensor_b64"] == ref["tensor_b64"], chunk_size
        assert resp["workpiece_ids"] == ["WP-FIRST", "WP-SECOND"]


def test_field_name_and_y_part_override_resolved(client):
    y = bytes(64 * 64)
    uv = bytes(32 * 64)
    meta = {
        "frames": [{
            "frame_id": "f1", "width": 64, "height": 64,
            "y_stride": 64, "uv_stride": 64,
            "y_part": "y-custom-field", "uv_part": "uv-custom-field",
        }],
        "crops": [{"frame_id": "f1", "workpiece_id": "WP-CUSTOM",
                   "x": 0, "y": 0, "width": 16, "height": 16}],
    }
    body = build_raw_multipart(
        meta, y, uv,
        y_field="y-custom-field", uv_field="uv-custom-field",
        y_filename=None, uv_filename=None)
    r = client.post("/v1/nv12/batch-crops", content=body,
                    headers={"Content-Type": CT})
    assert r.status_code == 200, r.text
    assert r.json()["workpiece_ids"] == ["WP-CUSTOM"]

    # Default field-name convention y_<frame_id> / uv_<frame_id>.
    meta2 = {k: v for k, v in meta.items()}
    meta2["frames"] = [{k: v for k, v in meta["frames"][0].items()
                        if k not in ("y_part", "uv_part")}]
    body2 = build_raw_multipart(
        meta2, y, uv, y_field="y_f1", uv_field="uv_f1",
        y_filename=None, uv_filename=None)
    r2 = client.post("/v1/nv12/batch-crops", content=body2,
                     headers={"Content-Type": CT})
    assert r2.status_code == 200, r2.text


def test_missing_plane_part_rejects_whole_batch_400(client):
    y, uv, w, h = _planes_with_prefix_attack()
    meta = _meta(w, h)
    body = build_raw_multipart(meta, y, uv, include_uv=False)
    r = client.post("/v1/nv12/batch-crops", content=body,
                    headers={"Content-Type": CT})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == "MISSING_PLANE_PART"
    assert "tensor_b64" not in r.json()


def test_multipart_plane_length_mismatch_rejects_whole_batch_400(client):
    y, uv, w, h = _planes_with_prefix_attack()
    meta = _meta(w, h)

    body_y_short = build_raw_multipart(meta, y[:-1], uv)
    r = client.post("/v1/nv12/batch-crops", content=body_y_short,
                    headers={"Content-Type": CT})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == "PLANE_LENGTH_MISMATCH"
    assert err["details"]["plane"] == "Y"
    assert err["details"]["expected_bytes"] == h * 64
    assert err["details"]["actual_bytes"] == len(y) - 1
    assert "tensor_b64" not in r.json()

    body_uv_bad = build_raw_multipart(meta, y, uv[10:])
    r2 = client.post("/v1/nv12/batch-crops", content=body_uv_bad,
                     headers={"Content-Type": CT})
    assert r2.status_code == 400
    err2 = r2.json()["error"]
    assert err2["code"] == "PLANE_LENGTH_MISMATCH"
    assert err2["details"]["plane"] == "UV"
    assert err2["details"]["expected_bytes"] == (h // 2) * 64
    assert "tensor_b64" not in r2.json()


def test_malformed_multipart_returns_bad_multipart_400(client):
    r = client.post("/v1/nv12/batch-crops",
                    content=b"this body has no boundary delimiter",
                    headers={"Content-Type": CT})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "BAD_MULTIPART"
