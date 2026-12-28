from typing import Any, Callable, Dict

from returnguard.governance.opa_engine import OPAPolicyEngine
from returnguard.utils.exceptions import ReturnGuardException
from returnguard.utils.logger import logger


class ContextForgeMCPGateway:
    """IBM ContextForge-style MCP Governance Gateway — enforces OPA checks on every tool call."""

    def __init__(self, opa_engine: OPAPolicyEngine) -> None:
        self.opa_engine = opa_engine
        self._tool_registry: Dict[str, Callable[..., Any]] = {}

    def register_tool(self, tool_name: str, func: Callable[..., Any]) -> None:
        self._tool_registry[tool_name] = func

    def invoke_tool(
        self,
        tool_name: str,
        caller_authenticated: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Verify tool permission via OPA Policy Engine (fail-closed) before executing tool."""
        auth = self.opa_engine.authorize_tool_call(tool_name, caller_authenticated=caller_authenticated)
        if not auth["allow"]:
            logger.warning(f"ContextForge MCP blocked tool call: {auth['reason']}")
            raise ReturnGuardException(auth["reason"])

        if tool_name not in self._tool_registry:
            raise ReturnGuardException(f"MCP tool '{tool_name}' is not registered in MCP Tools Server.")

        return self._tool_registry[tool_name](**kwargs)
