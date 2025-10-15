"""
This file contains utilities to adapt the inference calls to various providers 
"""
import enum
import yaml
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Any, Literal
import fire
import functools
import os

from azure.identity import (ChainedTokenCredential, AzureCliCredential,
                            ManagedIdentityCredential,
                            get_bearer_token_provider)

from src.llm_client.utils.reusable_classes import (
    Message, AssistantMessage, RoleType, ContentType
)

# Update _MODEL_DETAILS_FPATH to use an absolute path
_MODEL_DETAILS_FPATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../models.yaml')


class ProviderAPI(enum.Enum):
    OPENAI = "openai"
    AZURE = "azure"
    ANTHROPIC = "anthropic"
    COHERE = "cohere"
    GOOGLE = "google"


_SupportedProviders = Literal[
    "openai",
    "anthropic",
    "azure",
    "google"
]


def get_token(provider: ProviderAPI) -> str | None:

    if provider == ProviderAPI.AZURE:
        scope = "api://trapi/.default"
        credential = get_bearer_token_provider(ChainedTokenCredential(
            AzureCliCredential(),
            ManagedIdentityCredential(),
        ), scope)
        token = credential()
    elif provider == ProviderAPI.OPENAI:
        with open("./secrets.yaml", "r") as f:
            secrets = yaml.safe_load(f)
            token = secrets["openai"]
    elif provider == ProviderAPI.ANTHROPIC:
        with open("./secrets.yaml", "r") as f:
            secrets = yaml.safe_load(f)
            token = secrets["anthropic"]
    elif provider == ProviderAPI.GOOGLE:
        with open("./secrets.yaml", "r") as f:
            secrets = yaml.safe_load(f)
            token = secrets["google"]
    else:
        raise NotImplementedError(
            f"Provider {provider} is not implemented for token retrieval.")

    return token


@dataclass
class InputAPI:
    url: str
    headers: dict[str, str]
    payload: dict[str, Any]


@dataclass
class OutputAPI:
    completion: str
    input_tokens: int
    output_tokens: int
    error: Optional[str] = None
    identifier: Optional[str | int] = None
    model_name: Optional[str] = None
    model_provider: Optional[str] = None

    def to_assistant_message(self) -> AssistantMessage:
        """
        Converts this OutputAPI instance to an AssistantMessage.
        """
        return AssistantMessage(
            content=self.completion,
            content_type=ContentType.TEXT,
            model_name=self.model_name,
            model_provider=self.model_provider,
        )


@dataclass
class _MessageAPI:
    role_field_name: str
    role_field_value: str
    content_field_name: str
    content_field_value: str
    content_field_type_name: Optional[str] = None
    content_field_type_value: Optional[str] = None


@dataclass
class LMConfig:
    temperature: float = 0.2
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    stop: Optional[list[str]] = None
    logit_bias: Optional[dict[str, int]] = None
    seed: Optional[int] = None
    system_instructions: Optional[str] = None
    log_probs: Optional[bool] = None


@dataclass
class _ModelDetails:
    model_name: str
    model_deployment_name: str
    model_builder: str
    provider: str
    _model_version: Optional[str] = None
    _agg_request_rate: Optional[int] = None
    _request_rate_window: Optional[int] = None

    @classmethod
    def from_dict(cls, model_name, provider, data: dict[str, Any]) -> "_ModelDetails":
        """
        Create an instance of _ModelDetails from a dictionary.
        """
        return cls(
            model_name=model_name,
            provider=provider,
            model_deployment_name=data["DeploymentName"],
            model_builder=data["ModelBuilder"],
            _model_version=data.get("ModelVersion"),
            _agg_request_rate=data.get("AggregatedRequestRate"),
            _request_rate_window=data.get("RequestRateWindow")
        )

    @functools.cached_property
    def rate_num_requests_per_minute(self) -> Optional[int]:
        if self._agg_request_rate is not None and self._request_rate_window is not None:
            try:
                self._agg_request_rate = int(self._agg_request_rate)
                self._request_rate_window = int(self._request_rate_window)
                window_norm = self._request_rate_window / 60
                return int(self._agg_request_rate / window_norm)
            except:
                return None
        return None


def lookup_model_details(
        model_name,
        provider: ProviderAPI,
        deployment_name: Optional[str] = None) -> _ModelDetails:

    if provider not in [ProviderAPI.AZURE, ProviderAPI.ANTHROPIC, ProviderAPI.GOOGLE]:
        raise ValueError(
            f"Provider {provider} is not supported for model details lookup.")

    with open(_MODEL_DETAILS_FPATH, "r") as f:
        model_details = yaml.safe_load(f)

    # look for the model in the model details
    if model_name not in model_details:
        raise ValueError(
            f"Model {model_name} not found in model details file: {_MODEL_DETAILS_FPATH}")

    details_list = model_details[model_name]
    # get model with most
    if deployment_name is not None:
        details_list = [
            details for details in details_list if details["DeploymentName"] == deployment_name]

    if not details_list:
        raise ValueError(
            f"Model {model_name} with deployment {deployment_name} not found in model details file: {_MODEL_DETAILS_FPATH}")

    # take the model with the highest request rate
    detail_objects = [_ModelDetails.from_dict(
        model_name=model_name,
        provider=provider.value,
        data=details) for details in details_list]
    detail_objects.sort(
        key=lambda x: x.rate_num_requests_per_minute or 0, reverse=True)

    return detail_objects[0]


class LMAdapter(ABC):

    def __init__(self, provider: ProviderAPI, model_name: str, **kwargs):
        self.provider = provider
        self.model_name = model_name
        self.token = get_token(self.provider)

    @abstractmethod
    def prepare_call(
        self,
        messages: list[_MessageAPI],
        config: Optional[LMConfig] = None) -> InputAPI: ...

    @abstractmethod
    def process_response(self, response: dict) -> OutputAPI: ...

    @abstractmethod
    def format_prompt(self, prompt: Message) -> _MessageAPI: ...

    def format_prompt_iterable(self, prompts: list[Message]) -> list[_MessageAPI]:
        """
        Formats a list of InternalPrompt objects into a list of Prompt objects.
        """
        return [self.format_prompt(prompt) for prompt in prompts]

    def __repr__(self):
        return f"{self.__class__.__name__}(provider={self.provider}, name={self.model_name})"


@dataclass
class GoogleAdapter(LMAdapter):
    """
    An adapter for Google's API to prepare payloads and process responses.
    """

    def __init__(self, model_name: str):
        super().__init__(provider=ProviderAPI.GOOGLE, model_name=model_name)

    def prepare_call(
        self,
        messages: list[_MessageAPI],
        config: Optional[LMConfig] = None
    ) -> InputAPI:

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.token}"

        headers = {
            "Content-Type": "application/json",
            # "x-goog-api-key": self.token
        }

        system_message = None
        system_messages = [
            msg for msg in messages if msg.role_field_value == RoleType.SYSTEM.value]
        if system_messages:
            if len(system_messages) > 1:
                raise ValueError(
                    "Google API only supports a single system message.")
            system_message = {
                "parts": [
                    {
                        system_messages[0].content_field_name: system_messages[0].content_field_value
                    }
                ]
            }
            # take out system messages from messages
            messages = [
                msg for msg in messages if msg.role_field_value != RoleType.SYSTEM.value]

        if not messages:
            raise ValueError(
                "At least one message is required for Google API.")

        if len(messages) == 1 and messages[0].role_field_value == RoleType.ASSISTANT.value:
            raise ValueError(
                "Google API requires a user message but only an assistant message was provided."
            )

        payload = {
            "contents": [{
                message.role_field_name: message.role_field_value,
                "parts": [
                    {
                        message.content_field_name: message.content_field_value
                    }
                ]
            } for message in messages]
        }

        if system_message is not None:
            payload["system_instruction"] = system_message  # type: ignore

        # Add generation config if provided
        if config:
            generation_config = {}

            if config.temperature is not None:
                generation_config["temperature"] = config.temperature
            if config.top_p is not None:
                generation_config["topP"] = config.top_p  # Note: camelCase
            if config.max_tokens is not None:
                generation_config["maxOutputTokens"] = config.max_tokens
            if config.stop is not None:
                generation_config["stopSequences"] = config.stop if isinstance(
                    config.stop, list) else [config.stop]
            if config.seed is not None:
                generation_config["seed"] = config.seed
            if config.log_probs is not None:
                generation_config["logProbs"] = config.log_probs

            if generation_config:
                payload["generationConfig"] = generation_config  # type: ignore

        return InputAPI(url=url, headers=headers, payload=payload)

    def process_response(self, response: dict) -> OutputAPI:
        # Handle error responses
        if "error" in response:
            return OutputAPI(
                completion="",
                input_tokens=0,
                output_tokens=0,
                error=response["error"]
            )

        # Extract the text from the response
        try:
            # Google's response structure
            completion = response["candidates"][0]["content"]["parts"][0]["text"]

            # Get token counts if available
            usage_metadata = response.get("usageMetadata", {})
            input_tokens = usage_metadata.get("promptTokenCount", 0)
            output_tokens = usage_metadata.get("candidatesTokenCount", 0)

        except (KeyError, IndexError) as e:
            return OutputAPI(
                completion="",
                input_tokens=0,
                output_tokens=0,
                error=f"Failed to parse response: {str(e)}"
            )

        return OutputAPI(
            completion=completion,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            error=None
        )

    def format_prompt(self, prompt: Message) -> _MessageAPI:
        # Google uses "user" and "model" as roles
        if prompt.role == RoleType.USER:
            role = "user"
        elif prompt.role == RoleType.ASSISTANT:
            role = "model"  # Google uses "model" instead of "assistant"
        elif prompt.role == RoleType.SYSTEM:
            # Google doesn't have a direct system role
            # Common workaround is to prepend to first user message
            # or use as a user message with instructions
            role = "system"
        else:
            raise ValueError(f"Unknown role type: {prompt.role}")

        return _MessageAPI(
            role_field_name="role",
            role_field_value=role,
            content_field_name="text",  # Google uses "parts" structure
            content_field_value=prompt.content
        )


@dataclass
class OpenAIAdapter(LMAdapter):
    """
    An adapter for OpenAI's API to prepare payloads and process responses.
    """

    def __init__(self, model_name: str):

        super().__init__(provider=ProviderAPI.OPENAI, model_name=model_name)

    def prepare_call(
        self,
        messages: list[_MessageAPI],
        config: Optional[LMConfig] = None
    ) -> InputAPI:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.token}"
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    message.role_field_name: message.role_field_value,
                    message.content_field_name: message.content_field_value,
                    (message.content_field_type_name if message.content_field_type_name else "type"): (
                        message.content_field_type_value if message.content_field_type_value else "text"
                    )
                } for message in messages
            ]
        }

        if config:
            if config.temperature is not None:
                payload["temperature"] = config.temperature
            if config.top_p is not None:
                payload["top_p"] = config.top_p
            if config.max_tokens is not None:
                payload["max_tokens"] = config.max_tokens
            if config.presence_penalty is not None:
                payload["presence_penalty"] = config.presence_penalty
            if config.frequency_penalty is not None:
                payload["frequency_penalty"] = config.frequency_penalty
            if config.stop is not None:
                payload["stop"] = config.stop
            if config.logit_bias is not None:
                payload["logit_bias"] = config.logit_bias
            if config.seed is not None:
                payload["seed"] = config.seed

        return InputAPI(url=url, headers=headers, payload=payload)

    def process_response(self, response: dict) -> OutputAPI:
        return OutputAPI(
            completion=response["choices"][0]["message"]["content"],
            input_tokens=response.get("usage", {}).get("prompt_tokens", 0),
            output_tokens=response.get("usage", {}).get(
                "completion_tokens", 0),
            error=response.get("error"))

    def format_prompt(self, prompt: Message) -> _MessageAPI:

        if prompt.role == RoleType.USER:
            role = "user"
        elif prompt.role == RoleType.ASSISTANT:
            role = "assistant"
        elif prompt.role == RoleType.SYSTEM:
            role = "system"
        elif prompt.role == RoleType.FUNCTION:
            role = "function"
        else:
            raise ValueError(f"Unknown role type: {prompt.role}")

        return _MessageAPI(
            role_field_name="role",
            role_field_value=role,
            content_field_name="content",
            content_field_value=prompt.content
        )


@dataclass
class AzureAdapter(LMAdapter):
    """
    An adapter for Azure's OpenAI API to prepare payloads and process responses.

    see the following link for supported TRAPI models and deployment information:
    https://dev.azure.com/msresearch/TRAPI/_wiki/wikis/TRAPI.wiki/15124/Deployment-Model-Information

    """

    def __init__(
            self,
            model_name: str,
            model_builder: str,
            endpoint: str = "https://trapi.research.microsoft.com/gcr/shared/",
            api_version: str = "2024-05-01-preview"):

        super().__init__(provider=ProviderAPI.AZURE, model_name=model_name)
        self.model_builder = model_builder
        self.endpoint = endpoint
        self.api_version = api_version

    def prepare_call(
        self,
        messages: list[_MessageAPI],
        config: Optional[LMConfig] = None
    ) -> InputAPI:
        url = f"{self.endpoint}/{self.model_builder}/deployments/{self.model_name}"
        if self.model_builder != "openai":
            url += "/openai"  # odd TRAPI requirement
        url += f"/chat/completions?api-version={self.api_version}"

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.token}"
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    message.role_field_name: message.role_field_value,
                    message.content_field_name: message.content_field_value,
                } for message in messages
            ]
        }

        if config:
            if config.temperature is not None:
                payload["temperature"] = config.temperature
            if config.top_p is not None:
                payload["top_p"] = config.top_p
            if config.max_tokens is not None:
                payload["max_tokens"] = config.max_tokens
            if config.presence_penalty is not None:
                payload["presence_penalty"] = config.presence_penalty
            if config.frequency_penalty is not None:
                payload["frequency_penalty"] = config.frequency_penalty
            if config.stop is not None:
                payload["stop"] = config.stop
            if config.logit_bias is not None:
                payload["logit_bias"] = config.logit_bias
            if config.seed is not None:
                payload["seed"] = config.seed

        return InputAPI(url=url, headers=headers, payload=payload)

    def process_response(self, response: dict) -> OutputAPI:

        return OutputAPI(
            completion=response["choices"][0]["message"]["content"],
            input_tokens=response.get("usage", {}).get("prompt_tokens", 0),
            output_tokens=response.get("usage", {}).get(
                "completion_tokens", 0),
            error=response.get("error"))

    def format_prompt(self, prompt: Message) -> _MessageAPI:
        if prompt.role == RoleType.USER:
            role = "user"
        elif prompt.role == RoleType.ASSISTANT:
            role = "assistant"
        elif prompt.role == RoleType.SYSTEM:
            role = "system"
        elif prompt.role == RoleType.FUNCTION:
            role = "function"
        else:
            raise ValueError(f"Unknown role type: {prompt.role}")

        return _MessageAPI(
            role_field_name="role",
            role_field_value=role,
            content_field_name="content",
            content_field_value=prompt.content
        )


@dataclass
class AnthropicAdapter(LMAdapter):
    """
    An adapter for Anthropic's API to prepare payloads and process responses.
    """

    def __init__(self, model_name: str):
        super().__init__(provider=ProviderAPI.ANTHROPIC, model_name=model_name)

    def prepare_call(
        self,
        messages: list[_MessageAPI],
        config: Optional[LMConfig] = None
    ) -> InputAPI:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "content-type": "application/json",
            "x-api-key": f"{self.token}",
            "anthropic-version": "2023-06-01"
        }

        system_message = None
        system_messages = [
            msg for msg in messages if msg.role_field_value == RoleType.SYSTEM.value]
        if system_messages:
            if len(system_messages) > 1:
                raise ValueError(
                    "Anthropic API only supports a single system message.")
            system_message = system_messages[0].content_field_value
            messages = [
                msg for msg in messages if msg.role_field_value != RoleType.SYSTEM.value]

        if not messages:
            raise ValueError(
                "At least one message is required for Anthropic API.")
        if len(messages) == 1 and messages[0].role_field_value == RoleType.ASSISTANT.value:
            raise ValueError(
                "Anthropic API requires at least one user message but only an assistant message was provided."
            )
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    message.role_field_name: message.role_field_value,
                    message.content_field_name: message.content_field_value,
                } for message in messages
            ],
            "max_tokens": 2048
        }
        if system_message:
            payload["system"] = system_message

        if config:
            if config.temperature is not None:
                payload["temperature"] = config.temperature
            if config.max_tokens is not None:
                payload["max_tokens"] = config.max_tokens

        return InputAPI(url=url, headers=headers, payload=payload)

    def process_response(self, response: dict) -> OutputAPI:
        completion = response.get("content", [])
        if completion:
            completion = completion[0].get('text', '')
        output = OutputAPI(
            completion=completion,
            input_tokens=response.get('usage', {}).get("input_tokens", 0),
            output_tokens=response.get('usage', {}).get("output_tokens", 0),
            error=response.get("error"))
        return output

    def format_prompt(self, prompt: Message) -> _MessageAPI:
        if prompt.role == RoleType.USER:
            role = "user"
        elif prompt.role == RoleType.ASSISTANT:
            role = "assistant"
        elif prompt.role == RoleType.SYSTEM:
            role = "system"  # Note: Anthropic API does NOT interleave system messages
        else:
            raise ValueError(f"Unknown role type: {prompt.role}")

        return _MessageAPI(
            role_field_name="role",
            role_field_value=role,
            content_field_name="content",
            content_field_value=prompt.content
        )


def example(
        provider: _SupportedProviders = ProviderAPI.AZURE.value,
        model_name: str = 'Meta-Llama-3.1-8B-Instruct',
        prompt: str = "Give me three of your favorite movie titles and nothing else.",
        num_samples: int = 1,
        temperature: float = 0.2,
) -> None:
    pass


# Example usage:
if __name__ == "__main__":
    fire.Fire(example)
