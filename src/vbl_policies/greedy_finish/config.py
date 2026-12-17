from dataclasses import dataclass

from ..common.scheduling import positive


@dataclass(frozen=True)
class GreedyFinishConfig:
    quantum: int = 16
    capacity: int = 32

    def __post_init__(self):
        positive(self.quantum, "quantum")
        positive(self.capacity, "capacity")
