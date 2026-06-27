import copyreg
from typing import Any, Literal, Optional, Type, TypedDict, Union, cast

import numpy as np
from litellm import (
    completion,
    completion_cost,
    embedding,
    get_model_info,
    supports_function_calling,
    supports_response_schema,
    token_counter,
)
from litellm.exceptions import BadRequestError, Timeout
from pydantic import BaseModel

from rdagent.log import LogColors
from rdagent.log import rdagent_logger as logger
from rdagent.oai.backend.base import APIBackend
from rdagent.oai.llm_conf import LLMSettings


# NOTE: Patching! Otherwise, the exception will call the constructor and with following error:
# `BadRequestError.__init__() missing 2 required positional arguments: 'model' and 'llm_provider'`
def _reduce_no_init(exc: Exception) -> tuple:
    cls = exc.__class__
    return (cls.__new__, (cls,), exc.__dict__)


# suppose you want to apply this to MyError
for cls in [BadRequestError, Timeout]:
    copyreg.pickle(cls, _reduce_no_init)


class LiteLLMSettings(LLMSettings):

    class Config:
        env_prefix = "LITELLM_"
        """Use `LITELLM_` as prefix for environment variables"""

    # Placeholder for LiteLLM specific settings, so far it's empty


LITELLM_SETTINGS = LiteLLMSettings()
ACC_COST = 0.0


# ---------------------------------------------------------------------------
# Multi-provider Router (optional — activated when LITELLM_ROUTER_CONFIG is set)
#
# The YAML format is identical to litellm Proxy's config.yaml, so the same
# file can be used to start a litellm proxy server:
#
#   litellm --config llm_router.yaml
#
# Example:
#   model_list:
#     - model_name: primary
#       litellm_params:
#         model: openai/glm-4.5
#         api_key: your-zai-key
#         api_base: https://open.bigmodel.cn/api/paas/v4
#     - model_name: backup
#       litellm_params:
#         model: openai/MiniMax-M3
#         api_key: your-mm-key
#         api_base: https://api.minimaxi.com/v1
#   router_settings:
#     fallbacks:
#       - primary: [backup]
#     num_retries: 2
#     cooldown_time: 60
# ---------------------------------------------------------------------------
_LITELLM_ROUTER = None  # type: Optional[Any]
_ROUTER_PRIMARY_GROUP = "primary"

if LITELLM_SETTINGS.router_config:
    import yaml as _yaml
    from litellm import Router as _Router
    from pathlib import Path as _Path

    _cfg_path = _Path(LITELLM_SETTINGS.router_config)
    if not _cfg_path.is_absolute():
        _cfg_path = _Path.cwd() / _cfg_path
    with open(_cfg_path) as _f:
        _router_cfg = _yaml.safe_load(_f)

    # Build Router params — mirror litellm Proxy's load_config logic:
    # model_list from top-level, everything else from router_settings.
    _router_params: dict[str, Any] = {"model_list": _router_cfg["model_list"]}

    _router_settings = _router_cfg.get("router_settings", {})
    _valid_args = set(_Router.get_valid_args())
    for _k, _v in _router_settings.items():
        if _k in _valid_args and _k != "model_list":
            _router_params[_k] = _v
        else:
            logger.warning(f"router_settings '{_k}' is not a valid Router arg, skipping.")

    _ROUTER_PRIMARY_GROUP = _router_cfg["model_list"][0]["model_name"]
    _LITELLM_ROUTER = _Router(**_router_params)
    logger.info(
        f"LiteLLM Router enabled ({_cfg_path.name}, {len(_router_cfg['model_list'])} deployment(s)).",
    )
else:
    logger.info("LiteLLM Router not configured. Using single-model mode.")


class LiteLLMAPIBackend(APIBackend):
    """LiteLLM implementation of APIBackend interface"""

    _has_logged_settings: bool = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if not self.__class__._has_logged_settings:
            logger.info(f"{LITELLM_SETTINGS}")
            logger.log_object(LITELLM_SETTINGS.model_dump(), tag="LITELLM_SETTINGS")
            self.__class__._has_logged_settings = True
        super().__init__(*args, **kwargs)

    def _calculate_token_from_messages(self, messages: list[dict[str, Any]]) -> int:
        """
        Calculate the token count from messages
        """
        num_tokens = token_counter(
            model=LITELLM_SETTINGS.chat_model,
            messages=messages,
        )
        logger.info(f"{LogColors.CYAN}Token count: {LogColors.END} {num_tokens}", tag="debug_litellm_token")
        return num_tokens

    def _create_embedding_inner_function(self, input_content_list: list[str]) -> list[list[float]]:
        """
        Call the embedding function.

        Fallback: If the configured provider does not support embeddings (e.g.
        MiniMax, some local models), falls back to a deterministic local hash-based
        embedding.  The hash embedding is sufficient for CoSTEER's knowledge-graph
        similarity matching, which is the only consumer.
        """
        model_name = LITELLM_SETTINGS.embedding_model
        logger.info(f"{LogColors.GREEN}Using emb model{LogColors.END} {model_name}", tag="debug_litellm_emb")
        if LITELLM_SETTINGS.log_llm_chat_content:
            logger.info(
                f"{LogColors.MAGENTA}Creating embedding{LogColors.END} for: {input_content_list}",
                tag="debug_litellm_emb",
            )
        try:
            response = embedding(
                model=model_name,
                input=input_content_list,
            )
            response_list = [data["embedding"] for data in response.data]
        except Exception as e:
            logger.warning(
                f"Embedding API failed ({e}); falling back to local hash embedding.",
            )
            response_list = [self._local_hash_embed(text) for text in input_content_list]
        return response_list

    @staticmethod
    def _local_hash_embed(text: str, dim: int = 256) -> list[float]:
        """Deterministic hash-based embedding via character n-gram hashing.

        Used as a fallback when the LLM provider has no embedding endpoint.
        Returns a normalized ``dim``-dimensional vector.
        """
        import hashlib
        import math

        vec = [0.0] * dim
        tokens = text.lower().replace("_", " ").split()
        for token in tokens:
            for n in [2, 3, 4]:
                for i in range(len(token) - n + 1):
                    gram = token[i : i + n]
                    h = int(hashlib.md5(gram.encode()).hexdigest(), 16)
                    idx = h % dim
                    sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
                    vec[idx] += sign
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    class CompleteKwargs(TypedDict):
        model: str
        temperature: float
        max_tokens: int | None
        reasoning_effort: Literal["low", "medium", "high"] | None

    def get_complete_kwargs(self) -> CompleteKwargs:
        """
        return several key settings for completion
        getting these values from settings makes it easier to adapt to backend calls in agent systems.
        """
        # Call LiteLLM completion
        # In Router mode, use the logical group name; otherwise the actual model.
        if _LITELLM_ROUTER is not None:
            model = _ROUTER_PRIMARY_GROUP
        else:
            model = LITELLM_SETTINGS.chat_model
        temperature = LITELLM_SETTINGS.chat_temperature
        max_tokens = LITELLM_SETTINGS.chat_max_tokens
        reasoning_effort = LITELLM_SETTINGS.reasoning_effort

        if LITELLM_SETTINGS.chat_model_map:
            for t, mc in LITELLM_SETTINGS.chat_model_map.items():
                if t in logger._tag:
                    model = mc["model"]
                    if "temperature" in mc:
                        temperature = float(mc["temperature"])
                    if "max_tokens" in mc:
                        max_tokens = int(mc["max_tokens"])
                    if "reasoning_effort" in mc:
                        if mc["reasoning_effort"] in ["low", "medium", "high"]:
                            reasoning_effort = cast(Literal["low", "medium", "high"], mc["reasoning_effort"])
                        else:
                            reasoning_effort = None
                    break
        return self.CompleteKwargs(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )

    def _create_chat_completion_inner_function(  # type: ignore[no-untyped-def] # noqa: C901, PLR0912, PLR0915
        self,
        messages: list[dict[str, Any]],
        response_format: Optional[Union[dict, Type[BaseModel]]] = None,
        *args,
        **kwargs,
    ) -> tuple[str, str | None]:
        """
        Call the chat completion function
        """

        if response_format and not supports_response_schema(model=LITELLM_SETTINGS.chat_model):
            # Deepseek will enter this branch
            logger.warning(
                f"{LogColors.YELLOW}Model {LITELLM_SETTINGS.chat_model} does not support response schema, ignoring response_format argument.{LogColors.END}",
                tag="llm_messages",
            )
            response_format = None

        if response_format:
            kwargs["response_format"] = response_format

        if LITELLM_SETTINGS.log_llm_chat_content:
            logger.info(self._build_log_messages(messages), tag="llm_messages")

        complete_kwargs = self.get_complete_kwargs()
        model = complete_kwargs["model"]

        # Use Router if configured (multi-provider fallback), else direct completion
        if _LITELLM_ROUTER is not None:
            response = _LITELLM_ROUTER.completion(
                messages=messages,
                stream=LITELLM_SETTINGS.chat_stream,
                **complete_kwargs,
                **kwargs,
            )
        else:
            response = completion(
                messages=messages,
                stream=LITELLM_SETTINGS.chat_stream,
                max_retries=0,
                **complete_kwargs,
                **kwargs,
            )
        if LITELLM_SETTINGS.log_llm_chat_content:
            logger.info(f"{LogColors.GREEN}Using chat model{LogColors.END} {model}", tag="llm_messages")

        if LITELLM_SETTINGS.chat_stream:
            if LITELLM_SETTINGS.log_llm_chat_content:
                logger.info(f"{LogColors.BLUE}assistant:{LogColors.END}", tag="llm_messages")
            content = ""
            finish_reason = None
            for message in response:
                if message["choices"][0]["finish_reason"]:
                    finish_reason = message["choices"][0]["finish_reason"]
                if "content" in message["choices"][0]["delta"]:
                    chunk = (
                        message["choices"][0]["delta"]["content"] or ""
                    )  # when finish_reason is "stop", content is None
                    content += chunk
                    if LITELLM_SETTINGS.log_llm_chat_content:
                        logger.info(LogColors.CYAN + chunk + LogColors.END, raw=True, tag="llm_messages")
            if LITELLM_SETTINGS.log_llm_chat_content:
                logger.info("\n", raw=True, tag="llm_messages")
        else:
            content = str(response.choices[0].message.content)
            finish_reason = response.choices[0].finish_reason
            finish_reason_str = (
                f"({LogColors.RED}Finish reason: {finish_reason}{LogColors.END})"
                if finish_reason and finish_reason != "stop"
                else ""
            )
            if LITELLM_SETTINGS.log_llm_chat_content:
                logger.info(
                    f"{LogColors.BLUE}assistant:{LogColors.END} {finish_reason_str}\n{content}", tag="llm_messages"
                )

        global ACC_COST
        try:
            cost = completion_cost(model=model, messages=messages, completion=content)
        except Exception as e:
            logger.warning(f"Cost calculation failed for model {model}: {e}. Skip cost statistics.")
            cost = np.nan
        else:
            ACC_COST += cost
            if LITELLM_SETTINGS.log_llm_chat_content:
                logger.info(
                    f"Current Cost: ${float(cost):.10f}; Accumulated Cost: ${float(ACC_COST):.10f}; {finish_reason=}",
                )
        try:
            prompt_tokens = token_counter(model=model, messages=messages)
            completion_tokens = token_counter(model=model, text=content)
        except ValueError as e:
            logger.warning(f"Token counting failed for model {model}: {e}. Skip token statistics.")
            prompt_tokens = 0
            completion_tokens = 0
        logger.log_object(
            {
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost": cost,
                "accumulated_cost": ACC_COST,
            },
            tag="token_cost",
        )
        return content, finish_reason

    def supports_response_schema(self) -> bool:
        """
        Check if the backend supports function calling
        """
        return supports_response_schema(model=LITELLM_SETTINGS.chat_model) and LITELLM_SETTINGS.enable_response_schema

    @property
    def chat_token_limit(self) -> int:
        """Suggest an input token limit, ensuring enough space in the context window for the maximum output tokens."""
        try:
            model_info = get_model_info(LITELLM_SETTINGS.chat_model)
            if model_info is None:
                return super().chat_token_limit

            max_input = model_info.get("max_input_tokens")
            max_output = model_info.get("max_output_tokens")

            if max_input is None or max_output is None:
                return super().chat_token_limit

            max_input_tokens = max_input - max_output
            return max_input_tokens
        except Exception as e:
            return super().chat_token_limit
