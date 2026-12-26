"""Exercise the real configuration loader without starting the GUI."""
import ast
import json
import os
import sys
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


class ConfigLanguageTests(unittest.TestCase):
    def test_saved_language_is_validated_and_other_settings_are_preserved(self):
        source = Path(__file__).resolve().parents[1] / "app.py"
        app_class = next(n for n in ast.parse(source.read_text(encoding="utf-8")).body
                         if isinstance(n, ast.ClassDef) and n.name == "FinalStockAIEnhancerApp")
        loader = next(n for n in app_class.body if isinstance(n, ast.FunctionDef)
                      and n.name == "load_config")
        variables = {n.args[1].attr for n in ast.walk(loader)
                     if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                     and n.func.id == "apply"}
        variables.update({"selected_folder", "image_output_folder"})
        interpreter = tk.Tcl()
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "settings.json"
            namespace = dict(
                CONFIG_FILE=config, APP_DIR=Path(folder), json=json, os=os, sys=sys, tk=tk,
                TRANSLATIONS={"English": {}, "Čeština": {}},
                DEFAULT_ONLINE_METADATA_MODEL="default", DEFAULT_MODEL="default",
                DEFAULT_ONLINE_METADATA_PROFILE="default",
                OFFLINE_METADATA_MODELS={"metadata": "model"},
                ONLINE_UPSCALE_MODELS={"upscale": "model"},
                ONLINE_IMAGE_MODELS={"Stability AI": {}},
                OFFLINE_IMAGE_MODELS={"image": "model"},
            )
            exec(compile(ast.Module(body=[loader], type_ignores=[]), str(source), "exec"), namespace)
            for saved in ("cs", "", "Deutsch", 42, None, [], {}, "English", "Čeština"):
                with self.subTest(language=saved):
                    app = SimpleNamespace(**{name: tk.StringVar(master=interpreter)
                                            for name in variables})
                    app._loading_config = False
                    app._set_aside_broken_config = Mock()
                    payload = json.dumps({"language": saved, "model_name": "my-model"})
                    config.write_text(payload, encoding="utf-8")
                    namespace["load_config"](app)
                    expected = saved if isinstance(saved, str) and saved in namespace["TRANSLATIONS"] else "English"
                    self.assertEqual(app.language.get(), expected)
                    self.assertEqual(app.model_name.get(), "my-model")
                    self.assertFalse(app._loading_config)
                    app._set_aside_broken_config.assert_not_called()
                    self.assertEqual(config.read_text(encoding="utf-8"), payload)


if __name__ == "__main__":
    unittest.main()
