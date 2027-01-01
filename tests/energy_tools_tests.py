import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_energy  # noqa: E402

LOG = """[nvcr.profile] decode frame=0 type=I allocs=1 alloc_bytes=9 h2d=1/10 d2h=2/20 d2d=0/0 syncs=2
[nvcr.profile] stage entropy_decode cpu_ms=1.000
[nvcr.profile] stage p_prior.fp16 cuda_ms=2.000
[nvcr.profile] decode frame=1 type=P allocs=1 alloc_bytes=9 h2d=1/30 d2h=2/40 d2d=0/0 syncs=2
[nvcr.profile] stage entropy_decode cpu_ms=3.000
[nvcr.profile] stage p_prior.fp16 cuda_ms=4.000
Decoded 2 frame(s), codec time 0.010 s (200.000 fps)
"""


def row(build, frames, gpu, cpu, seconds, launches):
    return {"build": build, "operation": "decode", "qp": 21, "frames": frames, "launches": launches, "seconds": seconds,
            "total": {"gross_j": gpu + cpu}, "readings": {"gpu_board": {"gross_j": gpu}, "cpu_package": {"gross_j": cpu}}}


class EnergyTools(unittest.TestCase):
    def test_stages_are_per_frame(self):
        stages = compare_energy.parse_stages(LOG, 2)
        self.assertEqual(stages["gpu_ms"], {"p_prior.fp16": 3.0})
        self.assertEqual(stages["cpu_ms"], {"entropy_decode": 2.0})
        self.assertEqual(stages["bytes"], {"to_cpu": 30.0, "to_gpu": 20.0})

    def test_a_build_without_stages_is_refused(self):
        with self.assertRaises(SystemExit):
            compare_energy.parse_stages("Decoded 2 frame(s)", 2)

    def test_start_up_and_energy_per_frame(self):
        # 10 J + 2 J per frame on the GPU, 5 J + 1 J on the CPU; the short run was started twice.
        rows = [row("new", 97, 2 * 204, 2 * 102, 4.0, 2), row("new", 970, 1950, 975, 11.0, 1)]
        result, = compare_energy.summarize(rows)
        self.assertAlmostEqual(result["J"]["start_up"], 15)
        self.assertAlmostEqual(result["J"]["per_frame"], 3)
        self.assertAlmostEqual(result["GPU J"]["per_frame"], 2)


if __name__ == "__main__":
    unittest.main()
