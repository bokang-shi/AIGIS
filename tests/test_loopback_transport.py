"""Bounded disposition of already-rejected loopback POSTs on Windows."""
from email.message import Message
from io import BytesIO
from unittest.mock import MagicMock, patch
from wsgiref.simple_server import WSGIRequestHandler
import unittest

from aigis.release import staging


def handler(*, size=19, status=401, method="POST", address="127.0.0.1", path="/api/prepare"):
    request = object.__new__(staging._LocalRequest)
    request.client_address = (address, 12345)
    request.command = method
    request.path = path
    request.headers = Message()
    if size is not None:
        request.headers.add_header("Content-Length", str(size))
    request.connection = MagicMock()
    request.rfile = MagicMock()
    request.log_request(status, 50)
    return request


class LoopbackTransport(unittest.TestCase):
    def test_only_rejections_without_consumed_body(self):
        for code, route in ((401, "/api/prepare"), ("403", "/api/provider"), ("409", "/api/discovery")):
            with self.subTest(code=code, route=route):
                r = handler(status=code, path=route, size=500)
                r.rfile = BytesIO(b"x" * 501)
                r._discard_rejected_body()
                self.assertEqual(r.rfile.read(), b"x")
                timeout = r.connection.settimeout.call_args.args[0]
                self.assertGreater(timeout, 0)
                self.assertLessEqual(timeout, .05)

    def test_do_not_process_other_requests(self):
        for opts in (dict(status=200), dict(status=202), dict(status=409, path="/api/provider"),
                     dict(status=429), dict(method="GET"), dict(address="192.0.2.1")):
            with self.subTest(options=opts):
                r = handler(**opts)
                r._discard_rejected_body()
                r.connection.settimeout.assert_not_called()
                r.rfile.read1.assert_not_called()

    def test_size_framing_and_limit(self):
        duplicate = handler()
        duplicate.headers.add_header("Content-Length", "19")
        transfer = handler()
        transfer.headers.add_header("Transfer-Encoding", "chunked")
        invalid = [handler(size=n) for n in (None, 0, -1, "+1", " 19", "1.0", "1" * 9, staging.MAX_BYTES + 1)]
        for r in [duplicate, transfer, *invalid]:
            r._discard_rejected_body()
            r.rfile.read1.assert_not_called()
            r.connection.settimeout.assert_not_called()
        r = handler(size=staging.MAX_BYTES)
        r.rfile = BytesIO(b"x" * (staging.MAX_BYTES + 10))
        r._discard_rejected_body()
        self.assertEqual(r.rfile.tell(), staging.MAX_BYTES)

    def test_absolute_deadline_across_many_short_reads(self):
        r = handler(size=staging.MAX_BYTES)
        r.rfile.read1.return_value = b"x"
        with patch.object(staging.time, "monotonic", side_effect=[1, 1.01, 1.04, 1.06]):
            r._discard_rejected_body()
        self.assertEqual(r.rfile.read1.call_count, 2)
        self.assertEqual(r.rfile.read1.call_args.args[0], 65536)
        waits = [c.args[0] for c in r.connection.settimeout.call_args_list]
        self.assertAlmostEqual(waits[0], .04)
        self.assertAlmostEqual(waits[1], .01)

    def test_cleanup_after_disconnect_or_partial_read(self):
        for exc in (TimeoutError(), ConnectionAbortedError(), ConnectionResetError(), None):
            with self.subTest(error=type(exc).__name__):
                r = handler()
                r.rfile.read1.side_effect = exc
                r.rfile.read1.return_value = b""
                with patch.object(WSGIRequestHandler, "finish") as cleanup:
                    r.finish()
                cleanup.assert_called_once_with()

    def test_discard_does_not_parse_data(self):
        r = handler()
        r.rfile = BytesIO(b'{"malformed"')
        with patch.object(staging, "_payload") as parse:
            r._discard_rejected_body()
        parse.assert_not_called()


if __name__ == "__main__":
    unittest.main()
