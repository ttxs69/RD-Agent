from typing import Optional

from pydantic_settings import SettingsConfigDict

from rdagent.components.coder.CoSTEER.config import CoSTEERSettings
from rdagent.utils.env import (
    Env,
    LocalConf,
    LocalEnv,
    QlibCondaConf,
    QlibCondaEnv,
    QTDockerEnv,
    get_virtual_env_bin_path,
)


class ModelCoSTEERSettings(CoSTEERSettings):
    model_config = SettingsConfigDict(env_prefix="MODEL_CoSTEER_")

    env_type: str = "conda"  # "docker", "conda", or "local"
    """Environment to run model code in coder and runner.

    - 'docker': run inside a Docker container (default upstream behaviour,
      requires Docker daemon and a built image)
    - 'conda': run inside a local conda environment
    - 'local': run inside the current Python process's virtualenv
      (no Docker, no conda). Suitable for macOS / sandboxed CI / quick
      iteration. The venv's bin directory is detected automatically via
      the ``VIRTUAL_ENV`` environment variable; if you need a different
      interpreter on PATH, set ``bin_path`` on ``LocalConf`` explicitly.
    """


def get_model_env(
    conf_type: Optional[str] = None,
    extra_volumes: dict = {},
    running_timeout_period: int = 600,
    enable_cache: Optional[bool] = None,
) -> Env:
    conf = ModelCoSTEERSettings()
    if conf.env_type == "docker":
        env = QTDockerEnv()
    elif conf.env_type == "conda":
        env = QlibCondaEnv(conf=QlibCondaConf())
    elif conf.env_type == "local":
        # ``local`` runs model code inside the current virtualenv.
        # ``get_virtual_env_bin_path()`` returns the venv's bin directory
        # when ``VIRTUAL_ENV`` is set, or "" otherwise. We pass it as
        # ``bin_path`` so subprocesses inherit the venv's interpreter
        # first. If "" is passed, LocalEnv falls back to the system PATH
        # — same behaviour as before this change.
        env = LocalEnv(
            conf=LocalConf(
                default_entry="python main.py",
                bin_path=get_virtual_env_bin_path(),
            ),
        )
    else:
        raise ValueError(f"Unknown env type: {conf.env_type}")

    env.conf.extra_volumes = extra_volumes.copy()
    env.conf.running_timeout_period = running_timeout_period
    if enable_cache is not None:
        env.conf.enable_cache = enable_cache
    env.prepare()
    return env


MODEL_COSTEER_SETTINGS = ModelCoSTEERSettings()
