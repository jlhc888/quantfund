"""LLM agent layer (SPEC-13), layer L3: may import core and L1-L2 (data, features, labels) only; nothing at
L4-L7 imports it. Agents emit score proposals or downgrade-only risk flags — never weights, sizes or orders."""

from quantfund.agents.cache import PromptCache, PromptRecord, prompt_key
from quantfund.agents.llm import AnthropicLLM, LLMClient, LLMResponse, MockLLM
from quantfund.agents.runner import Budget, UsageStats, run_agent
from quantfund.agents.schema import Abstain, AgentOutput, AgentSignal, AgentSpec, Claim

__all__ = ["Abstain", "AgentOutput", "AgentSignal", "AgentSpec", "AnthropicLLM", "Budget", "Claim", "LLMClient",
           "LLMResponse", "MockLLM", "PromptCache", "PromptRecord", "UsageStats", "prompt_key", "run_agent"]
