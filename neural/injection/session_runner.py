"""
Project Session Runner demonstrating Zero-Token Latent Memory Interaction.
Simulates an isolated project session where prompt context remains fixed,
and all working knowledge is dynamically recalled and stored in a ProjectMemoryCartridge.
"""

from typing import Dict, Any, List, Optional
import torch
from memory.store.project_memory import ProjectMemoryCartridge, ProjectMemoryRecord
from neural.memory_adapter.latent_adapter import LatentMemoryAdapter
from neural.injection.latent_injector import LatentResidualInjector


class ProjectSessionRunner:
    """
    Orchestrates a project's execution session with latent memory injection.
    """

    def __init__(
        self,
        project_id: str,
        bootstrap_system_prompt: str,
        d_model: int = 5120,
        canonical_dim: int = 768,
        min_importance_threshold: float = 0.4,
    ) -> None:
        self.project_id = project_id
        self.bootstrap_prompt = bootstrap_system_prompt
        # Bootstrap tokens: Fixed initial prompt (system + tools) that does NOT grow
        self.bootstrap_tokens = max(1, len(bootstrap_system_prompt) // 4)

        self.cartridge = ProjectMemoryCartridge(
            project_id=project_id,
            canonical_dim=canonical_dim,
            min_importance_threshold=min_importance_threshold,
        )

        self.adapter = LatentMemoryAdapter(d_model=d_model, d_c=canonical_dim)
        self.injector = LatentResidualInjector(self.adapter)

    def execute_turn(
        self,
        current_subtask: str,
        synthetic_query_vector: torch.Tensor,
        generated_decision: Optional[str] = None,
        decision_importance: float = 0.5,
        decision_vector: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """
        Executes an inference turn:
        1. Context window strictly processes bootstrap prompt + immediate subtask (NO historical text accumulation).
        2. Recalls top-K relevant memories from ProjectCartridge in VRAM without prompt tokens.
        3. Applies latent residual injection at layer 16.
        4. Selectively commits important new decisions to project memory (filters out noise).
        """
        subtask_tokens = max(1, len(current_subtask) // 4)
        active_prompt_tokens = self.bootstrap_tokens + subtask_tokens

        # Retrieve latent memory buffer in VRAM (zero prompt tokens)
        vram_buffer, recalled_records = self.cartridge.get_vram_buffer(
            query_vector=synthetic_query_vector,
            top_k=5,
            min_score=0.3,
        )

        # Simulate forward pass hidden state at L_inj (batch=1, seq=1, d_model)
        mock_hidden = torch.randn(1, 1, self.adapter.d_model)

        # Latent injection
        _, effective_alpha = self.injector.inject(
            hidden_states=mock_hidden,
            memory_signal=vram_buffer,
            layer_idx=16,
        )

        committed_record = None
        if generated_decision and decision_vector:
            committed_record = self.cartridge.add_record(
                content=generated_decision,
                embedding=decision_vector,
                importance=decision_importance,
                tags=["decision"],
            )

        return {
            "project_id": self.project_id,
            "active_prompt_tokens": active_prompt_tokens,
            "recalled_memories_count": len(recalled_records),
            "recalled_memory_ids": [r.id for r in recalled_records],
            "effective_alpha": effective_alpha,
            "decision_committed": committed_record is not None,
            "total_project_memories": len(self.cartridge.records),
        }

    def delete_obsolete_memory(self, record_id: str) -> bool:
        """Destroys an obsolete or incorrect memory to free space."""
        return self.cartridge.delete_record(record_id, hard_delete=True)

    def clean_garbage_memories(self) -> int:
        """Sweeps away all memories below importance threshold or expired."""
        return self.cartridge.prune()

    def persist_to_ssd(self, directory: str = "cartridges") -> str:
        """Saves current cartridge to SSD."""
        return self.cartridge.save_cartridge(directory)

    def destroy_project(self, directory: str = "cartridges") -> bool:
        """Wipes the entire project's memory from SSD and RAM."""
        return self.cartridge.purge_storage(directory)
