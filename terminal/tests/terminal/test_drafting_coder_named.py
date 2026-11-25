"""#5240: DFlash2 on the Coder is an explicit opt-in. A DFlash2 chosen by name on the Coder starts DFlash2 with the stock pack (the Coder has no tuned pack) and no MTP
layer; Auto (and no choice) keeps the MTP on the Coder; DFlash2 named on any other model (Swift, NVFP4...) runs too, with the UNTESTED warning; setup fetches the stock pack only for the
named choice. The app's copies (resolveDrafter) are checked against the same rule by app/host/tests/policy-generated.test.mjs."""

from __future__ import annotations

import tempfile
import unittest

from strata_control import drafting
from tests.terminal import test_drafting as TD

CODER = "qwen3.8-flash-next-coder-iq1_m"


class CoderNamed(unittest.TestCase):
    run_config = TD.UnslothAndTheOtherFlashNextFiles.run_config

    def test_named_dflash2_runs_on_the_coder_with_the_stock_pack(self):
        for backend, archs in TD.UnslothAndTheOtherFlashNextFiles.HARDWARE:
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp:
                cfg, data, _mtp = self.run_config(CODER, tmp, "dflash2")
                d = drafting.apply(cfg, data_dir=data, backend=backend, archs=archs)
                args = cfg["args"]
                self.assertEqual((d.drafter, d.note), ("dflash2", ""))
                self.assertEqual(args[args.index("--draft-model") + 1], str(drafting.pack_path(data)))
                self.assertNotIn("--mtp", args)

    def test_auto_and_no_choice_keep_the_mtp_on_the_coder_except_where_dflash2_was_measured_faster(self):
        for mode in (None, "auto"):
            for backend, archs in (("cuda", ["sm_86"]), ("cuda", ["sm_75"]), ("cuda", ["sm_121"]), ("hip", ["gfx1151"]), ("metal", None)):
                with self.subTest(mode=mode, backend=backend, archs=archs), tempfile.TemporaryDirectory() as tmp:
                    cfg, data, _mtp = self.run_config(CODER, tmp, mode)
                    original = list(cfg["args"])
                    d = drafting.apply(cfg, data_dir=data, backend=backend, archs=archs)
                    self.assertEqual((d.drafter, cfg["args"]), ("mtp", original))
        self.assertEqual(drafting.choice_of("auto", family="coder", backend="cuda"), "mtp", "no card known: the MTP")
        self.assertEqual(drafting.choice_of("auto", model_name=CODER, backend="cuda", archs=["sm_86"]), "mtp")

    def test_auto_is_dflash2_for_the_coder_on_the_measured_cards(self):
        """The owner (2026-12-15, "Auto = DFlash2 + menu"): Auto runs DFlash2 on the Coder where it was measured faster (AUTO_DFLASH2_NAMED), with the stock pack."""
        cards = sorted(arch for backend, arch in drafting.AUTO_DFLASH2_NAMED if backend == "cuda")
        self.assertTrue(cards, "at least the RTX 4090 (sm_89)")
        self.assertIn("sm_89", cards)
        for arch in cards:
            for mode in (None, "auto"):
                with self.subTest(arch=arch, mode=mode), tempfile.TemporaryDirectory() as tmp:
                    cfg, data, _mtp = self.run_config(CODER, tmp, mode)
                    d = drafting.apply(cfg, data_dir=data, backend="cuda", archs=[arch])
                    args = cfg["args"]
                    self.assertEqual((d.drafter, d.note), ("dflash2", ""))
                    self.assertEqual(args[args.index("--draft-model") + 1], str(drafting.pack_path(data)))
                    self.assertNotIn("--mtp", args)
            self.assertEqual(drafting.choice_of("auto", model_name=CODER, backend="cuda", archs=[arch]), "dflash2", arch)
            self.assertEqual(drafting.choice_of("auto", family="coder", backend="cuda", archs=[arch]), "dflash2", arch)
            self.assertEqual(drafting.choice_of("mtp", family="coder", backend="cuda", archs=[arch]), "mtp", "a chosen MTP stays")
            self.assertEqual(drafting.choice_of("auto", family="swift", backend="cuda", archs=[arch]), "mtp", "only the Coder")
            self.assertEqual(drafting.choice_of("auto", family="nvfp4", backend="cuda", archs=[arch]), "mtp", "only the Coder")
        self.assertEqual(drafting.choice_of("auto", family="coder", backend="hip", archs=["sm_89"]), "mtp", "keyed by engine family too")

    def test_named_dflash2_runs_on_any_model_with_a_warning(self):
        for name in ("qwen3.8-flash-next-nvfp4-nvfp4", "swift-1.5-iq2_xs", "qwen3.8-flash-next-swift-iq2_xs"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                cfg, data, _mtp = self.run_config(name, tmp, "dflash2")
                d = drafting.apply(cfg, data_dir=data, backend="cuda", archs=["sm_89"])
                self.assertEqual((d.drafter, d.note, d.warning), ("dflash2", "", drafting.UNTESTED))
                self.assertIn("--draft", cfg["args"])
        for family in ("swift", "nvfp4", "qwen36"):
            self.assertEqual(drafting.choice_of("dflash2", family=family, backend="cuda"), "dflash2", family)
            self.assertEqual(drafting.choice_of("auto", family=family, backend="cuda"), "mtp", family)

    def test_no_warning_on_measured_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, data, _mtp = self.run_config(CODER, tmp, "dflash2")
            self.assertEqual(drafting.apply(cfg, data_dir=data, backend="cuda", archs=["sm_89"]).warning, "")
        self.assertEqual(drafting.untested_warning(None, "gyro"), "")
        self.assertEqual(drafting.untested_warning("swift-1.5-iq3_xxs"), drafting.UNTESTED)

    def test_the_named_rule(self):
        self.assertFalse(drafting.supported_model(CODER))
        self.assertFalse(drafting.supported_model(None, "swift"))
        for name, family in ((CODER, None), (None, "coder"), (None, "swift"), ("swift-1.5-iq3_xxs", None)):
            self.assertTrue(drafting.supported_model(name, family, named=True), (name, family))
        self.assertEqual(drafting.NAMED_ONLY_FAMILIES, ("coder",))

    def test_setup_is_told_to_fetch_the_stock_pack_for_the_named_choice_and_for_auto_on_a_measured_card(self):
        with tempfile.TemporaryDirectory() as tmp:
            kw = dict(model_name=CODER, family="coder", data_dir=tmp, backend="cuda", archs=["sm_86"], args=[], vram_mib=24576)
            self.assertTrue(drafting.needs_pack("dflash2", **kw))
            self.assertFalse(drafting.needs_pack("auto", **kw))
            self.assertFalse(drafting.needs_tuned("dflash2", **kw), "no tuned pack for the Coder")
            self.assertTrue(drafting.wants_one_request("dflash2", **kw))
            kw["archs"] = ["sm_89"]
            self.assertTrue(drafting.needs_pack("auto", **kw), "Auto on the RTX 4090: the stock pack is fetched (the same pinned file as the other Flash-Next sets)")
            self.assertFalse(drafting.needs_tuned("auto", **kw))


if __name__ == "__main__":
    unittest.main()
