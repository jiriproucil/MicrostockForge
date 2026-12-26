import unittest
from unittest.mock import patch

import install_dependencies


class InstallerTests(unittest.TestCase):
    def test_supported_python_range_is_explicit(self):
        self.assertEqual(install_dependencies.MIN_PYTHON, (3, 10))
        self.assertEqual(install_dependencies.MAX_PYTHON, (3, 13))
        self.assertEqual(install_dependencies.READY_MARKER.name, ".microstockforge-3-runtime-ready")

    def test_requirements_guard_known_compatibility_boundaries(self):
        requirements = install_dependencies.REQUIREMENTS.read_text(encoding="utf-8")
        self.assertIn("numpy>=1.26,<2.0", requirements)
        self.assertIn("transformers>=4.57,<6.0", requirements)
        self.assertIn("torchvision", requirements)
        self.assertIn('bitsandbytes>=0.45; platform_system == "Windows" or platform_system == "Linux"', requirements)
        self.assertIn("sentencepiece>=0.2", requirements)

    def test_python_312_distutils_bridge_is_loaded_before_legacy_ai_libraries(self):
        app_source = (install_dependencies.APP_DIR / "upscale_runtime.py").read_text(encoding="utf-8")
        installer_source = (install_dependencies.APP_DIR / "install_dependencies.py").read_text(encoding="utf-8")
        self.assertLess(app_source.index("import setuptools"), app_source.index("from realesrgan import"))
        self.assertIn("import setuptools", installer_source)

    @patch("install_dependencies.run_pip")
    @patch("install_dependencies.has_nvidia_gpu", return_value=True)
    @patch("install_dependencies.platform.system", return_value="Windows")
    def test_windows_nvidia_uses_cuda_pytorch(self, _system, _gpu, run_pip):
        install_dependencies.install_pytorch()
        run_pip.assert_called_once_with(
            "install", "--upgrade", "torch", "torchvision",
            "--index-url", "https://download.pytorch.org/whl/cu128",
        )

    @patch("install_dependencies.run_pip")
    @patch("install_dependencies.platform.system", return_value="Darwin")
    def test_macos_uses_standard_mps_capable_pytorch(self, _system, run_pip):
        install_dependencies.install_pytorch()
        run_pip.assert_called_once_with("install", "--upgrade", "torch", "torchvision")


    @patch("install_dependencies.run_pip")
    @patch("install_dependencies.has_nvidia_gpu", return_value=True)
    @patch("install_dependencies.platform.system", return_value="Linux")
    def test_linux_nvidia_uses_cuda_pytorch(self, _system, _gpu, run_pip):
        install_dependencies.install_pytorch()
        run_pip.assert_called_once_with(
            "install", "--upgrade", "torch", "torchvision",
            "--index-url", "https://download.pytorch.org/whl/cu128",
        )

    @patch("install_dependencies.run_pip")
    @patch("install_dependencies.has_nvidia_gpu", return_value=False)
    @patch("install_dependencies.platform.system", return_value="Linux")
    def test_linux_without_nvidia_uses_cpu_wheels(self, _system, _gpu, run_pip):
        install_dependencies.install_pytorch()
        run_pip.assert_called_once_with(
            "install", "--upgrade", "torch", "torchvision",
            "--index-url", "https://download.pytorch.org/whl/cpu",
        )


if __name__ == "__main__":
    unittest.main()

