"""scripts/space_benchmarks_nav.py: the patch applies once, orders the top bar and links to every board."""
import re
import unittest

from scripts import space_benchmarks_nav as p

PAGE = "\n".join(old for old, _ in p.EDITS) + "".join(f'<section id="{i}">' for i, _ in p.BOARDS[1:])


class BenchmarksNavTest(unittest.TestCase):
    def test_patch(self):
        out = p.patch(PAGE)
        self.assertEqual(p.patch(out), out)
        nav = out[:out.index("<section")]
        self.assertEqual(re.findall(r">(\w+)</a>", nav), ["Methodology", "Benchmarks", "Table"])
        self.assertLess(out.index('id="benchmarks"'), out.index('id="deepswe-leaderboard"'))
        for i, _ in p.BOARDS:
            self.assertIn(f'href="#{i}"', out)

    def test_missing_board(self):
        with self.assertRaises(SystemExit):
            p.patch(PAGE.replace('id="omniscience-leaderboard"', ""))


if __name__ == "__main__":
    unittest.main()
