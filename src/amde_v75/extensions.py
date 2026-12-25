"""V8-Ready Extension Protocols (`DESIGNED` / `NOT_IMPLEMENTED` — zero fake stub logic).

Defines clean, typed extension boundaries so AMDE V8 can plug in advanced intelligence,
world models, challengers, independent verifiers, domain packs, and compilers without
rewriting V7.5 Core.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

EXTENSION_STATUS = "DESIGNED_PROTOCOL_ONLY"


@runtime_checkable
class DiscoveryStrategy(Protocol):
    name: str
    def propose_candidates(self, state: Mapping[str, Any], *, budget: int) -> list[dict[str, Any]]: ...


@runtime_checkable
class WorldModel(Protocol):
    name: str
    def predict_outcome(self, candidate: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]: ...


@runtime_checkable
class Challenger(Protocol):
    name: str
    def challenge(self, claim: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]: ...


@runtime_checkable
class IndependentVerifier(Protocol):
    name: str
    def verify(self, artifact_digest: str, contract: Mapping[str, Any]) -> dict[str, Any]: ...


@runtime_checkable
class DomainPack(Protocol):
    domain_id: str
    schema_version: str
    def describe(self) -> dict[str, Any]: ...


@runtime_checkable
class BackendCompiler(Protocol):
    backend_id: str
    def supports_contract(self, contract_version: str) -> bool: ...


V8_EXTENSION_CAPABILITIES: dict[str, str] = {
    "DiscoveryStrategy": "DESIGNED",
    "WorldModel": "DESIGNED",
    "Challenger": "DESIGNED",
    "IndependentVerifier": "DESIGNED",
    "DomainPack": "DESIGNED",
    "BackendCompiler": "DESIGNED",
}
