import csv
import tempfile
import threading
import unittest
from pathlib import Path

from microstock_utils import (
    RequestPacer,
    parse_retry_delay,
    stock_csv_rows,
    write_stock_csv_files,
)


class RetryDelayTests(unittest.TestCase):
    def test_gemini_retry_info_body(self):
        body = '{"error":{"code":429,"details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"17s"}]}}'
        self.assertEqual(parse_retry_delay(body), 17.0)

    def test_headers_take_priority(self):
        self.assertEqual(parse_retry_delay('"retryDelay": "40s"', {"Retry-After": "7"}), 7.0)
        self.assertEqual(parse_retry_delay(None, {"retry-after-ms": "2500"}), 2.5)

    def test_default_and_clamping(self):
        self.assertEqual(parse_retry_delay("rate limited"), 20.0)
        self.assertEqual(parse_retry_delay('"retryDelay":"9999s"'), 300.0)
        self.assertEqual(parse_retry_delay(None, {"retry-after": "bad"}, default=5), 5.0)


class PacerTests(unittest.TestCase):
    def test_waits_only_remaining_interval(self):
        now = [100.0]
        slept = []
        pacer = RequestPacer(4.0, clock=lambda: now[0])
        self.assertTrue(pacer.wait(sleep=slept.append))
        now[0] += 1.5
        self.assertTrue(pacer.wait(sleep=slept.append))
        self.assertEqual(slept, [2.5])

    def test_stop_event_interrupts(self):
        pacer = RequestPacer(30.0)
        stop = threading.Event()
        pacer.wait(stop)
        stop.set()
        self.assertFalse(pacer.wait(stop))


class CsvTests(unittest.TestCase):
    records = [{
        "filename": "C:/x/JPG/red_truck.jpg",
        "title": "Red truck on  highway",
        "description": "",
        "keywords": ["truck", "road, highway", "", "transport"],
    }]

    def test_adobe_rows(self):
        rows = stock_csv_rows(self.records, "adobe_stock")
        self.assertEqual(rows[0], ["Filename", "Title", "Keywords", "Category", "Releases"])
        self.assertEqual(rows[1], ["red_truck.jpg", "Red truck on highway", "truck, road highway, transport", "", ""])

    def test_shutterstock_uses_title_when_description_missing(self):
        rows = stock_csv_rows(self.records, "shutterstock")
        self.assertEqual(rows[1][:3], ["red_truck.jpg", "Red truck on highway", "truck, road highway, transport"])
        self.assertEqual(rows[1][4:], ["no", "no", "no"])

    def test_files_written_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = write_stock_csv_files(self.records, tmp, "20261107-2000")
            second = write_stock_csv_files(self.records, tmp, "20261107-2000")
            self.assertEqual(len(first), 2)
            self.assertTrue(all(p.exists() for p in first + second))
            self.assertNotEqual(set(first), set(second))
            with open(first[0], newline="", encoding="utf-8") as handle:
                self.assertEqual(list(csv.reader(handle))[1][0], "red_truck.jpg")
            self.assertEqual(write_stock_csv_files([], tmp, "x"), [])


if __name__ == "__main__":
    unittest.main()
