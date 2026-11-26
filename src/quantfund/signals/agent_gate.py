"""Re-export of the agent gate (SPEC-04 §04.6 / SPEC-13), which lives in ``quantfund.agents.gate``."""

from quantfund.agents.gate import (  # noqa: F401
    SIGN,
    Abstain,
    AgentSignal,
    Rejection,
    abstention_warnings,
    blend,
    gate,
    gate_v2,
)

__all__ = ["SIGN", "Abstain", "AgentSignal", "Rejection", "abstention_warnings", "blend", "gate", "gate_v2"]
