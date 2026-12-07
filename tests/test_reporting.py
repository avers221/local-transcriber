import unittest
import io
import json
import math

from stt_app.reporting import (LineBuffer, Reporter, explain_download_warning,
                               InferenceEta, format_duration)
from stt_app.messages import REPORTING_MESSAGES


class ReportingTests(unittest.TestCase):
    def test_known_nonfatal_warnings(self):
        self.assertEqual(REPORTING_MESSAGES["symlink_warning"],
                         explain_download_warning(
                             "huggingface_hub cache-system uses symlinks by default"))
        self.assertEqual(REPORTING_MESSAGES["xet_warning"],
                         explain_download_warning(
                             "Xet Storage is enabled for this repo, but hf_xet is not installed"))
        self.assertIsNone(explain_download_warning("CUDA out of memory"))

    def test_durations(self):
        cases = [
            (-1, REPORTING_MESSAGES["duration_seconds"].format(seconds=0)),
            (0, REPORTING_MESSAGES["duration_seconds"].format(seconds=0)),
            (59, REPORTING_MESSAGES["duration_seconds"].format(seconds=59)),
            (60, REPORTING_MESSAGES["duration_minutes"].format(minutes=1, seconds=0)),
            (125, REPORTING_MESSAGES["duration_minutes"].format(minutes=2, seconds=5)),
            (3661, REPORTING_MESSAGES["duration_hours"].format(
                hours=1, minutes=1, seconds=1)),
        ]
        for seconds, expected in cases:
            with self.subTest(seconds=seconds):
                self.assertEqual(format_duration(seconds), expected)

    def test_event_protocol(self):
        stream = io.StringIO()
        message = "synthetic completion message"
        Reporter(True, stream).emit("completed", message,
                                    json_path="sample.json")
        event = json.loads(stream.getvalue())
        self.assertEqual(event["v"], 1)
        self.assertEqual(event["json_path"], "sample.json")

    def test_fragmented_utf8_and_lines(self):
        stream = LineBuffer()
        data = "synthetic device: cpu\r\nend".encode()
        lines = []
        for byte in data:
            lines.extend(stream.feed(bytes([byte])))
        lines.extend(stream.feed(b"", final=True))
        self.assertEqual(lines, ["synthetic device: cpu", "end"])

    def test_eta_all_states_return_a_consistent_result_shape(self):
        expected = {"processed", "total", "processed_audio_sec",
                    "total_audio_sec", "remaining_audio_sec", "eta_sec",
                    "ready", "remaining"}
        cases = [
            (InferenceEta(), {"total_segments": 10, "processed_segments": 1,
                              "total_audio_sec": 100, "processed_audio_sec": 10}, 1),
            (InferenceEta(), {"total_segments": 10, "processed_segments": 10,
                              "total_audio_sec": 100, "processed_audio_sec": 100}, 3),
        ]
        for eta, event, now in cases:
            with self.subTest(processed=event["processed_segments"]):
                self.assertEqual(set(eta.update(event, now)), expected)

        warming = InferenceEta(warmup_intervals=2)
        warming.update({"total_segments": 10, "processed_segments": 1,
                        "total_audio_sec": 100, "processed_audio_sec": 10}, 1)
        state = warming.update({"total_segments": 10, "processed_segments": 2,
                                "total_audio_sec": 100, "processed_audio_sec": 20}, 2)
        self.assertEqual(set(state), expected)

    def test_eta_rejects_duplicate_updates_and_estimates_from_observed_batches(self):
        eta = InferenceEta(warmup_intervals=1)

        def event(processed):
            return {"total_segments": 100, "processed_segments": processed,
                    "total_audio_sec": 1000, "processed_audio_sec": processed * 10,
                    "inference_elapsed_sec": processed / 10}

        self.assertTrue(eta.update(event(10), 0)["ready"])
        self.assertIsNone(eta.update(event(10), 1))
        self.assertTrue(eta.update(event(20), 10)["ready"])
        state = eta.update(event(30), 20)
        self.assertEqual(state["eta_sec"], 70)
        self.assertEqual(eta.update(event(100), 30)["eta_sec"], 0)

    def test_eta_smooths_slow_batch_outlier_with_monotonic_timestamps(self):
        eta = InferenceEta(warmup_intervals=2, window=5)
        state = None
        for processed, now in [(10, 1), (20, 2), (30, 20), (40, 21), (50, 22), (60, 23)]:
            state = eta.update({"total_segments": 100,
                                "processed_segments": processed,
                                "total_audio_sec": 100,
                                "processed_audio_sec": processed,
                                "inference_elapsed_sec": now}, now)
        self.assertTrue(state["ready"])
        self.assertLess(state["eta_sec"], 200)
        self.assertTrue(math.isfinite(state["eta_sec"]))

    def test_eta_first_batch_can_use_real_elapsed_time(self):
        eta = InferenceEta()
        state = eta.update({"total_segments": 100, "processed_segments": 10,
                            "total_audio_sec": 10000, "processed_audio_sec": 1000,
                            "inference_elapsed_sec": 20}, 20)
        self.assertTrue(state["ready"])
        self.assertEqual(state["eta_sec"], 180)

    def test_eta_scales_by_audio_duration_not_segment_count(self):
        eta = InferenceEta(warmup_intervals=1)
        updates = [
            {"total_segments": 100, "processed_segments": 10,
             "total_audio_sec": 10000, "processed_audio_sec": 1000},
            {"total_segments": 100, "processed_segments": 20,
             "total_audio_sec": 10000, "processed_audio_sec": 2000},
            {"total_segments": 100, "processed_segments": 30,
             "total_audio_sec": 10000, "processed_audio_sec": 5000},
        ]
        eta.update({**updates[0], "inference_elapsed_sec": 10}, 10)
        eta.update({**updates[1], "inference_elapsed_sec": 10}, 10)
        state = eta.update({**updates[2], "inference_elapsed_sec": 20}, 20)
        self.assertAlmostEqual(state["eta_sec"], 50 / 3)
