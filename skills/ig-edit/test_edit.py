"""python3 -m unittest test_edit.py   (no model or video needed)"""
import unittest

import edit


def words(*rows):
    return [{"w": w, "s": s, "e": e} for w, s, e in rows]


class EditTests(unittest.TestCase):
    def test_a_word_timed_inside_a_pause_is_not_lost(self):
        ws = edit.snap(words(("hours", 1.0, 0), ("first.", 2.1, 0), ("Then", 3.8, 0)), [(2.0, 4.0)])
        self.assertLess(ws[1]["s"], 2.0)
        self.assertEqual(ws[2]["s"], 4.0)
        timed, _ = edit.retime(ws, edit.keep_ranges(ws, [(2.0, 4.0)], 5.0, False))
        self.assertEqual([w["w"] for w in timed], ["hours", "first.", "Then"])
        self.assertTrue(all(a["s"] <= b["s"] for a, b in zip(timed, timed[1:])))

    def test_fillers_leave_picture_and_captions(self):
        ws = words(("Um", 0.5, 0.9), ("look", 1.0, 1.4))
        keep = edit.keep_ranges(ws, [], 2.0, False)
        self.assertFalse(any(a < 0.7 < b for a, b in keep))
        self.assertEqual([w["w"] for w in edit.retime(ws, keep)[0]], ["look"])

    def test_script_fixes_spelling_but_not_meaning(self):
        ws = words(("in", 0, 1), ("Titusil", 1, 2), ("for", 2, 3), ("ninety", 3, 4))
        out, odd = edit.fix_from_script(ws, "in Titusville for fifty", [])
        self.assertEqual([w["w"] for w in out][:3], ["in", "Titusville", "for"])
        self.assertEqual(out[3]["w"], "ninety")
        self.assertEqual(odd[0]["script"], "fifty")

    def test_names_do_not_swallow_ordinary_words(self):
        names = (edit.HERE / "names.txt").read_text().split()
        ws = words(("Easter", 0, 1), ("Indian", 1, 2), ("Brevird,", 2, 3))
        edit.fix_names(ws, names)
        self.assertEqual([w["w"] for w in ws], ["Easter", "Indian", "Brevard,"])

    def test_captions_never_overlap(self):
        cs = edit.chunk(words(("One", 0, .3), ("two.", .3, .6), ("Three", .7, 1)))
        self.assertEqual(len(cs), 2)
        self.assertLessEqual(edit.caption_end(cs, 0, 1), .7)


if __name__ == "__main__":
    unittest.main()
