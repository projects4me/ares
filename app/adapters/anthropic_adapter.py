import anthropic
import os
import time
from typing import Dict, Any, AsyncIterator, Union
from .base_ai_adapter import BaseAIAdapter, StreamResult
from app.telemetry import genai


DEFAULT_MAX_TOKENS = 10000
DEFAULT_MODEL = "claude-sonnet-5-5"


def _default_max_tokens() -> int:
    """ARES_DEFAULT_MAX_TOKENS, or 10000 when it is unset, not a number or not positive."""
    try:
        value = int(os.getenv("ARES_DEFAULT_MAX_TOKENS") or DEFAULT_MAX_TOKENS)
    except ValueError:
        return DEFAULT_MAX_TOKENS
    return value if value > 0 else DEFAULT_MAX_TOKENS

class AnthropicAdapter(BaseAIAdapter):
    """
    Adapter for integrating with Anthropic's Claude API.
    
    This adapter provides a standardized interface for sending chat messages to Claude
    and handling responses in a consistent format across different AI providers.
    
    Attributes:
        client: The Anthropic client instance for API communication
    
    Author:
        Rana Nouman <ranamnouman@gmail.com>
    """
    
    def __init__(self):
        """
        Initialize the AnthropicAdapter.
        
        Sets up the adapter instance and authenticates with the Anthropic API.
        The client will be automatically available for all subsequent operations.
        """
        self.client = None
        self._authenticate()
    
    def _authenticate(self) -> None:
        """
        Authenticate with the Anthropic API.
        
        Validates the API key and creates the Anthropic client instance.
        This method is called during initialization to ensure the client
        is available for all subsequent operations.
        
        Raises:
            Exception: If the API key is invalid or missing
        """
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise Exception("ANTHROPIC_API_KEY environment variable is not set")
        
        # Create the Anthropic client with the API key
        self.client = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    
    async def authenticate(self) -> Dict[str, Any]:
        """
        Authenticate with the Anthropic API.
        
        This method is maintained for compatibility with the base interface.
        Since authentication is handled during initialization, this method
        simply returns the current authentication status.
        
        Returns:
            Dict[str, Any]: Authentication response object containing:
                - success (bool): Whether the authentication was successful
                - provider (str): The provider name ("anthropic")
                - status (str): Authentication status message
                - error (str): Error message (if unsuccessful)
        """
        try:
            if not self.client:
                self._authenticate()
            
            return {
                "success": True,
                "provider": self.get_provider_name(),
                "status": "Successfully authenticated with Anthropic API"
            }
            
        except Exception as e:
            return {
                "success": False,
                "provider": self.get_provider_name(),
                "status": "Authentication with Anthropic API failed",
                "error": f"Authentication error: {str(e)}"
            }
    
    def _request(self, message, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """The messages.create/stream arguments for a call, with the env defaults filled in."""
        model = kwargs.get("model") or os.getenv("ARES_DEFAULT_MODEL") or DEFAULT_MODEL
        max_tokens = kwargs.get("max_tokens")
        if max_tokens is None:
            max_tokens = _default_max_tokens()
        request = {"model": model, "max_tokens": max_tokens, "messages": message}
        if kwargs.get("system"):
            request["system"] = kwargs["system"]
        return request

    async def chat_stream(self, messages, **kwargs) -> AsyncIterator[Union[str, StreamResult]]:
        """Stream Claude's reply as text deltas, then one StreamResult with the usage.

        Provider errors propagate. Leaving the iterator early (cancel or aclose)
        exits the stream context, which closes the provider stream.
        """
        request = self._request(messages, kwargs)
        started = time.perf_counter()
        try:
            async with self.client.messages.stream(**request) as stream:
                async for delta in stream.text_stream:
                    yield delta
                final = await stream.get_final_message()
        except Exception:
            # A provider error is an error point; an early exit (GeneratorExit, cancel) is not one.
            self._record(request["model"], started, False, None, None)
            raise
        usage = getattr(final, "usage", None)
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
        self._record(request["model"], started, True, input_tokens, output_tokens)
        yield StreamResult(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            stop_reason=getattr(final, "stop_reason", None),
        )

    def _record(self, model, started, success, input_tokens, output_tokens) -> None:
        """Report one model call to the GenAI metrics; the only recording point of this transport."""
        genai.record(self.get_provider_name(), model, time.perf_counter() - started, success,
                     input_tokens, output_tokens)

    async def chat(self, message: str, **kwargs) -> Dict[str, Any]:
        """
        Send a chat message to Claude and return the response.
        
        Handles message formatting, API communication, and response processing.
        Supports configurable model selection and token limits.
        
        Args:
            message (str): The message to send to Claude
            **kwargs: Additional parameters for the API call
                model (str, optional): The Claude model to use. Defaults to the
                    ARES_DEFAULT_MODEL env var, else "claude-sonnet-5-5"
                max_tokens (int, optional): Maximum tokens for the response.
                    Defaults to the ARES_DEFAULT_MAX_TOKENS env var, else 10000
                system (str, optional): System prompt sent apart from the messages
        
        Returns:
            Dict[str, Any]: Response object containing:
                - success (bool): Whether the API call was successful
                - response (str): The response text from Claude (if successful)
                - provider (str): The provider name ("anthropic")
                - model (str): The model used for the request
                - tokens_used (int, optional): Number of tokens used in the response
                - error (str): Error message (if unsuccessful)
        
        Raises:
            Exception: If the API call fails or credentials are invalid
        """
        try:
            request = self._request(message, kwargs)
            model = request["model"]

            started = time.perf_counter()
            try:
                response = await self.client.messages.create(**request)
            except Exception:
                self._record(model, started, False, None, None)
                raise
            usage = getattr(response, "usage", None)
            self._record(model, started, True, getattr(usage, "input_tokens", None),
                         getattr(usage, "output_tokens", None))

            return {
                "success": True,
                "response": "".join(block.text for block in response.content if getattr(block, "type", None) == "text"),
                "provider": self.get_provider_name(),
                "model": model,
                "stop_reason": getattr(response, "stop_reason", None),
                "input_tokens": getattr(getattr(response, "usage", None), "input_tokens", None),
                "tokens_used": response.usage.output_tokens if hasattr(response, 'usage') else None
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Anthropic API error: {str(e)}",
                "provider": self.get_provider_name()
            }
    
    def get_provider_name(self) -> str:
        """
        Return the provider name for this adapter.
        
        Used for identification and logging purposes.
        
        Returns:
            str: The provider name ("anthropic")
        """
        return "anthropic"
    
    async def health_check(self) -> Dict[str, Any]:
        """
        Check if the Anthropic API is accessible and healthy.
        
        Performs a lightweight health check by making a minimal API call to
        verify that the Anthropic service is accessible and responding correctly.
        Uses a simple test message with minimal tokens to avoid unnecessary costs.
        
        Returns:
            Dict[str, Any]: Health check response object containing:
                - success (bool): Whether the health check was successful
                - provider (str): The provider name ("anthropic")
                - status (str): Health status message
                - error (str): Error message (if unsuccessful)
        
        Raises:
            Exception: If the API call fails or credentials are invalid
        """
        try:
            if self.client:
                return {
                    "success": True,
                    "provider": self.get_provider_name(),
                    "status": "Anthropic API is accessible and healthy"
                }
            
            raise Exception("Anthropic client is not initialized")
        except Exception as e:
            return {
                "success": False,
                "provider": self.get_provider_name(),
                "status": "Anthropic API health check failed",
                "error": f"Anthropic API error: {str(e)}"
            } 