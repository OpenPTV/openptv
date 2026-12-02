import unittest
import optv

class TestVersion(unittest.TestCase):
    def test_version_available(self):
        """Test that version is available and properly formatted."""
        self.assertTrue(hasattr(optv, '__version__'))
        self.assertIsInstance(optv.__version__, str)
        # Check version format: x.y.z, or of a pre-release, e.g. x.y.zrc1
        self.assertRegex(optv.__version__, r'^\d+\.\d+\.\d+((a|b|rc)\d+)?$')

if __name__ == '__main__':
    unittest.main()