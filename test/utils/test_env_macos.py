"""Tests for the macOS / Docker-free local environment support added in this PR.

These tests are intentionally narrow: they cover only the new code paths
introduced in this PR ("feat: add MODEL_CoSTEER_ENV_TYPE=local for
macOS / Docker-free hosts") and the upstream behaviour we rely on but
did not change. The Docker / Conda paths are pre-existing and are not
re-tested here.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

# Skip the whole module on Windows: get_virtual_env_bin_path() is
# POSIX-only and the test would need rewrite. RD-Agent does not support
# Windows upstream, so this is a safe skip.
if sys.platform == "win32":
    raise unittest.SkipTest("RD-Agent does not support Windows")

# Ensure rdagent is importable (parity with sibling test files).
sys.path.append(str(Path(__file__).resolve().parent.parent))

from rdagent.utils.env import (
    CondaConf,
    LocalConf,
    LocalEnv,
    get_virtual_env_bin_path,
)


class TestGetVirtualEnvBinPath(unittest.TestCase):
    """get_virtual_env_bin_path() must read VIRTUAL_ENV and return its bin path."""

    def test_returns_empty_string_when_virtual_env_unset(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VIRTUAL_ENV", None)
            self.assertEqual(get_virtual_env_bin_path(), "")

    def test_returns_posix_bin_path_when_virtual_env_set(self) -> None:
        with mock.patch.dict(os.environ, {"VIRTUAL_ENV": "/tmp/fake-venv"}):
            self.assertEqual(
                get_virtual_env_bin_path(), os.path.join("/tmp/fake-venv", "bin")
            )


class TestGetModelEnvLocalBranch(unittest.TestCase):
    """get_model_env() must return a LocalEnv when env_type == 'local'."""

    def test_get_model_env_returns_local_env_when_env_type_local(self) -> None:
        # The new branch introduced in this PR. We assert the *type* of the
        # returned env (not its full configuration) so the test stays
        # robust to future refactors that might rename internal fields.
        from rdagent.components.coder.model_coder.conf import get_model_env

        with mock.patch.dict(os.environ, {"MODEL_COSTEER_ENV_TYPE": "local"}):
            env = get_model_env()
            self.assertIsInstance(env, LocalEnv)

    def test_get_model_env_default_is_conda_not_local(self) -> None:
        # Sanity check: we did not change the default env_type from
        # "conda" to "local". The default is what users on existing
        # deployments get when they don't set MODEL_COSTEER_ENV_TYPE.
        from rdagent.components.coder.model_coder.conf import ModelCoSTEERSettings

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MODEL_COSTEER_ENV_TYPE", None)
            self.assertEqual(ModelCoSTEERSettings().env_type, "conda")


class TestCondaConfExistingBehaviour(unittest.TestCase):
    """Future-proof: lock in CondaConf's existing conda behaviour.

    This PR does not modify ``CondaConf`` — its purpose is to *guarantee*
    that future PRs do not silently redirect conda users to a venv when
    ``VIRTUAL_ENV`` happens to be set. The original macos-support branch
    on our fork did exactly that (and broke CI); this test makes that
    regression impossible.
    """

    def test_conda_conf_still_calls_conda_when_virtual_env_set(self) -> None:
        with mock.patch.dict(os.environ, {"VIRTUAL_ENV": "/tmp/fake-venv"}):
            with mock.patch("rdagent.utils.env.subprocess.run") as run_mock:
                # Mimic successful `conda run -n X env | grep PATH=`
                run_mock.return_value = mock.Mock(
                    stdout="PATH=/fake/conda/env/bin:/usr/bin\n",
                    stderr="",
                    returncode=0,
                )
                CondaConf(conda_env_name="some-env")
                # Verify conda was actually called (not skipped due to venv).
                run_mock.assert_called()
                called_cmd = run_mock.call_args[0][0]
                self.assertIn("conda", called_cmd)
                self.assertIn("some-env", called_cmd)


class TestModelFBWorkspaceLocalBranch(unittest.TestCase):
    """Lock in ``ModelFBWorkspace.execute()``'s ``env_type=local`` branch.

    Regression guard: without this branch, setting
    ``MODEL_CoSTEER_ENV_TYPE=local`` raises ``ValueError("Unknown
    env_type: local")`` from ``ModelFBWorkspace.execute()`` — even
    though ``get_model_env()`` and ``QlibFBWorkspace.execute()`` already
    accept ``local``. ``ModelFBWorkspace.execute()`` is a separate
    dispatch site at ``model_coder/model.py`` (the ``local`` branch is
    inside the ``if self.target_task.version == 1:`` block, so only the
    qlib model-training path is covered; the Kaggle path
    ``version != 1`` unconditionally uses ``KGDockerEnv()`` and is not
    affected by ``env_type`` — see the commit message for scope details).
    """

    def test_local_branch_does_not_raise(self) -> None:
        """The direct bug from reverse-reverse audit: local mode no longer crashes.

        Before the fix: ``execute()`` fell through ``if/elif docker/conda`` and
        hit ``raise ValueError(f"Unknown env_type: {MODEL_COSTEER_SETTINGS.env_type}")``.
        After the fix: a ``local`` branch constructs a ``LocalEnv`` and the
        method proceeds past the dispatch — that's the invariant we test.

        We patch ``LocalEnv`` at the import location used by
        ``model_coder/model.py``. When ``execute()`` falls into the new
        ``env_type == "local"`` branch, the patch fires. Asserting that
        ``LocalEnv()`` was called — and that ``prepare()`` and the
        downstream ``dump_python_code_run_and_get_results()`` were each
        called exactly once — proves the new branch was taken *and*
        drove ``execute()`` to its normal return path.

        **Important**: ``execute()`` is decorated with ``@cache_with_pickle``
        and the cache dir at *./pickle_cache* may already hold a stale result
        from a previous test run (the hash is deterministic on default args
        with an empty ``file_dict``). We forcibly disable the pickle cache
        for this test so the body of ``execute()`` always runs.
        """
        from rdagent.components.coder.model_coder import model as model_module

        # Build a stub that mimics ``LocalEnv``'s runtime surface used
        # by ``execute()``: ``prepare()`` (no-op) and
        # ``dump_python_code_run_and_get_results()`` (returns a
        # well-formed ``(log, results)`` pair).
        stub_local_env_instance = mock.Mock()
        stub_local_env_instance.prepare = mock.Mock()
        stub_local_env_instance.dump_python_code_run_and_get_results = mock.Mock(
            return_value=("log", ["feedback.pkl", "output.pkl"])
        )

        # Patch LocalEnv — its constructor returns our stub.
        with mock.patch.object(
            model_module, "LocalEnv", return_value=stub_local_env_instance
        ) as local_env_ctor_mock:
            with mock.patch.object(model_module, "MODEL_COSTEER_SETTINGS") as sm:
                sm.env_type = "local"
                workspace = model_module.ModelFBWorkspace(
                    target_task=mock.Mock(version=1, model_type="LSTM")
                )
                workspace.before_execute = mock.Mock()  # type: ignore[assignment]
                workspace.workspace_path = mock.Mock(spec=Path)
                # Disable the @cache_with_pickle decorator so this test
                # actually executes ``execute()``'s body (rather than
                # short-circuiting on a stale pickle).
                from rdagent.core.conf import RD_AGENT_SETTINGS

                original_cache_setting = RD_AGENT_SETTINGS.cache_with_pickle
                RD_AGENT_SETTINGS.cache_with_pickle = False
                try:
                    workspace.execute()
                finally:
                    RD_AGENT_SETTINGS.cache_with_pickle = original_cache_setting
            # If we reach here, the ``local`` branch fired and ``LocalEnv()``
            # was called. Asserting exactly-once guards against accidental
            # re-instantiation inside the method.
            local_env_ctor_mock.assert_called_once()
            stub_local_env_instance.prepare.assert_called_once()
            stub_local_env_instance.dump_python_code_run_and_get_results.assert_called_once()


if __name__ == "__main__":
    unittest.main()
