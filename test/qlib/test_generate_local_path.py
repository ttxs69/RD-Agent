"""Tests for the env_type dispatch in generate_data_folder_from_qlib().

These tests verify that the factor data generation pipeline respects
FACTOR_COSTEER_SETTINGS.env_type, dispatching to the correct
environment class without actually running the generation script.
"""

import unittest
from unittest import mock


class TestGenerateDataFolderDispatch(unittest.TestCase):
    """generate_data_folder_from_qlib() must dispatch on env_type."""

    def _patch_env_classes(self, utils_module):
        """Patch all env classes used by the dispatch and return the mocks."""
        qtdocker_mock = mock.Mock()
        conda_mock = mock.Mock()
        local_mock = mock.Mock()
        patches = [
            mock.patch.object(utils_module, "QTDockerEnv", return_value=qtdocker_mock),
            mock.patch.object(utils_module, "QlibCondaEnv", return_value=conda_mock),
            mock.patch.object(utils_module, "LocalEnv", return_value=local_mock),
            # Patch side-effecting parts of the function body that come
            # after qtde.prepare() and would touch the real filesystem.
            mock.patch("pathlib.Path.exists", return_value=True),
            mock.patch("pathlib.Path.mkdir"),
            mock.patch("shutil.copy"),
        ]
        return qtdocker_mock, conda_mock, local_mock, patches

    def _run_generate(self, env_type_value):
        """Run generate_data_folder_from_qlib with a given env_type setting."""
        from rdagent.scenarios.qlib.experiment import utils as utils_module

        qtdocker_mock, conda_mock, local_mock, patches = self._patch_env_classes(
            utils_module
        )
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        with mock.patch.object(
            utils_module, "FACTOR_COSTEER_SETTINGS"
        ) as settings_mock:
            settings_mock.env_type = env_type_value
            settings_mock.data_folder = "/tmp/test_data"
            settings_mock.data_folder_debug = "/tmp/test_data_debug"
            utils_module.generate_data_folder_from_qlib()
        return qtdocker_mock, conda_mock, local_mock

    def test_uses_local_env_when_env_type_local(self):
        """env_type='local' must construct LocalEnv, not Docker/Conda."""
        _, _, local_mock = self._run_generate("local")
        local_mock.prepare.assert_called_once()

    def test_uses_docker_when_env_type_docker(self):
        """env_type='docker' must construct QTDockerEnv."""
        qtdocker_mock, _, _ = self._run_generate("docker")
        qtdocker_mock.prepare.assert_called_once()

    def test_uses_conda_when_env_type_conda(self):
        """env_type='conda' must construct QlibCondaEnv."""
        _, conda_mock, _ = self._run_generate("conda")
        conda_mock.prepare.assert_called_once()

    def test_raises_on_unknown_env_type(self):
        """Unknown env_type must raise ValueError, not silently fall back."""
        from rdagent.scenarios.qlib.experiment import utils as utils_module

        with mock.patch.object(
            utils_module, "FACTOR_COSTEER_SETTINGS"
        ) as settings_mock:
            settings_mock.env_type = "kubernetes"
            with self.assertRaises(ValueError) as ctx:
                utils_module.generate_data_folder_from_qlib()
            self.assertIn("kubernetes", str(ctx.exception))


class TestFactorCoSTEERSettingsEnvType(unittest.TestCase):
    """FactorCoSTEERSettings must have an env_type field defaulting to 'docker'."""

    def test_default_env_type_is_docker(self):
        from rdagent.components.coder.factor_coder.config import (
            FactorCoSTEERSettings,
        )

        with mock.patch.dict("os.environ", {}, clear=False):
            import os

            os.environ.pop("FACTOR_COSTEER_ENV_TYPE", None)
            os.environ.pop("FACTOR_CoSTEER_ENV_TYPE", None)
            self.assertEqual(FactorCoSTEERSettings().env_type, "docker")

    def test_env_type_reads_from_env_var(self):
        from rdagent.components.coder.factor_coder.config import (
            FactorCoSTEERSettings,
        )

        with mock.patch.dict("os.environ", {"FACTOR_CoSTEER_ENV_TYPE": "local"}):
            self.assertEqual(FactorCoSTEERSettings().env_type, "local")


if __name__ == "__main__":
    unittest.main()
