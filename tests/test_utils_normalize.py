import unittest

from utils.normalize import to_bool, to_int


class TestNormalize(unittest.TestCase):
    def test_to_bool_none_uses_default(self):
        self.assertTrue(to_bool(None, default=True))

    def test_to_bool_string_variants(self):
        self.assertFalse(to_bool("false"))
        self.assertFalse(to_bool(""))
        self.assertTrue(to_bool("true"))
        self.assertTrue(to_bool("1"))
        self.assertTrue(to_bool("maybe"))

    def test_to_bool_numeric(self):
        self.assertFalse(to_bool(0))
        self.assertTrue(to_bool(2))

    def test_to_int_values(self):
        self.assertEqual(to_int("2"), 2)
        self.assertEqual(to_int(True), 1)
        self.assertEqual(to_int(None, default=7), 7)
        self.assertEqual(to_int("1.2", default=9), 9)


if __name__ == "__main__":
    unittest.main()
