"""The compiled extension must run against the cuDSS it was built for."""
import unittest

import torch

from grakone.core.extension import (
    _cudss_header_version, cudss_root, load_extension)


class CudssVersionTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_loaded_library_is_the_version_the_extension_was_built_for(self):
        native = load_extension()
        self.assertIsNotNone(native)
        compiled, loaded = native.cudss_version()
        self.assertEqual(compiled, _cudss_header_version(cudss_root()))
        # Option numbers moved between minor versions, so these must agree.
        self.assertEqual(compiled // 100, loaded // 100)


if __name__ == "__main__":
    unittest.main()
