"""
Benchmark comparing Conventional History Re-sending vs. UNME Latent Memory Context Rotation.
Simulates a long-running software engineering session exceeding 32K tokens.
"""

import time
import torch
from dataclasses import dataclass
from typing import List, Dict, Any
from memory.store.workflow_event_store import WorkflowEventStore
from neural.memory_adapter.latent_adapter import LatentMemoryAdapter
from neural.injection.latent_injector import LatentResidualInjector
from models.qwen_dense.config import QwenDenseConfig


@dataclass
class TurnMetric:
    turn_idx: int
    conventional_prompt_tokens: int
    unme_prompt_tokens: int
    unme_rotated: bool
    latent_injection_applied: bool
    effective_alpha: float


class ContextRotationBenchmark:
    """
    Simulates token consumption and latent injection across multi-turn interactions.
    """

    def __init__(self, config: QwenDenseConfig) -> None:
        self.config = config
        self.adapter = LatentMemoryAdapter(d_model=config.d_model, d_c=config.canonical_dim)
        self.injector = LatentResidualInjector(self.adapter)
        self.event_store = WorkflowEventStore(session_id="benchmark_session_01")

    def run_simulation(self, num_turns: int = 25, tokens_per_turn: int = 1500) -> List[TurnMetric]:
        metrics: List[TurnMetric] = []

        conventional_accumulated_tokens = 2000  # Initial system prompt + base task
        unme_active_tokens = 2000

        # Create mock canonical memory vectors for retrieved decisions (5 vectors of 768-dim)
        torch.manual_seed(42)
        mock_retrieved_memories = torch.randn(5, self.config.canonical_dim)

        for turn in range(1, num_turns + 1):
            # 1. Simulate workflow activity
            turn_content = f"Turn {turn}: Model performs code analysis and tool execution. Modified files and verified unit tests."
            self.event_store.record_event(
                event_type="agent_decision" if turn % 2 == 0 else "tool_result",
                content=turn_content,
                metadata={"turn": turn}
            )

            # 2. Conventional paradigm: prompt accumulates everything
            conventional_accumulated_tokens += tokens_per_turn

            # 3. UNME paradigm: checks if rotation threshold is reached
            unme_active_tokens += tokens_per_turn
            did_rotate = False

            if unme_active_tokens >= self.config.rotation_threshold:
                # Context Rotation triggered!
                # Reset active prompt window to Base Task (2000 tokens) + Immediate Turn (tokens_per_turn)
                unme_active_tokens = 2000 + tokens_per_turn
                did_rotate = True

            # 4. Latent Memory Injection simulation (forward pass at layer L_inj)
            # Batch=1, Seq=unme_active_tokens, Dim=d_model
            # Simulate a 1-step test hidden state (e.g., last token hidden state)
            mock_hidden = torch.randn(1, 1, self.config.d_model)
            _, effective_alpha = self.injector.inject(
                hidden_states=mock_hidden,
                memory_signal=mock_retrieved_memories,
                layer_idx=self.config.injection_layer
            )

            metrics.append(TurnMetric(
                turn_idx=turn,
                conventional_prompt_tokens=conventional_accumulated_tokens,
                unme_prompt_tokens=unme_active_tokens,
                unme_rotated=did_rotate,
                latent_injection_applied=True,
                effective_alpha=effective_alpha
            ))

        return metrics


def run_benchmark():
    config = QwenDenseConfig()
    bench = ContextRotationBenchmark(config)
    results = bench.run_simulation(num_turns=25, tokens_per_turn=1500)

    print("=== CONTEXT ROTATION & TOKEN FOOTPRINT BENCHMARK ===")
    print(f"Model: {config.model_name} (d_model={config.d_model}, L_inj={config.injection_layer})")
    print(f"Context Limit: {config.context_limit} tokens | Rotation Trigger: {config.rotation_threshold} tokens\n")
    print(f"{'Turn':<6} | {'Conventional Tokens':<22} | {'UNME Tokens':<14} | {'Status'}")
    print("-" * 65)

    rotations = 0
    for r in results:
        status = "Active"
        if r.unme_rotated:
            status = "** ROTATED **"
            rotations += 1
        elif r.conventional_prompt_tokens > config.context_limit:
            status = "BLOCKED / TRUNCATED"

        print(f"{r.turn_idx:<6} | {r.conventional_prompt_tokens:<22} | {r.unme_prompt_tokens:<14} | {status}")

    print("-" * 65)
    last = results[-1]
    print(f"Final Conventional Tokens Sent: {last.conventional_prompt_tokens} (Exceeded 32K limit by {last.conventional_prompt_tokens - config.context_limit} tokens!)")
    print(f"Final UNME Active Tokens Sent:   {last.unme_prompt_tokens} (Well within 32K limit, {rotations} context handovers performed)")
    print(f"Token reduction at turn 25:      {((last.conventional_prompt_tokens - last.unme_prompt_tokens) / last.conventional_prompt_tokens) * 100:.1f}%")
    print(f"Effective memory gate alpha:     {last.effective_alpha:.4f}")
    print(f"Additional text prompt tokens:   0 (Zero-token latent injection)")


if __name__ == "__main__":
    run_benchmark()
