"""Compact streamed training evidence using existing observation deduplication."""
from sts2_env.gym_env.card_coverage_logging import CoverageJournal


class CardPPOJournal(CoverageJournal):
    """No full native history retained in RAM or duplicated on disk.

    Exact learned decisions, transitions, endpoints and native RNG constructors
    persist. Other native events contribute distinct counters to the case receipt.
    """
    KEEP={'run_start','run_end','decision','transition','rng_constructor','native_reset',
          'native_step_error','rng_constructor_rejected','ppo_sample','ppo_episode','ppo_collection_error'}

    def append(self,kind,**record):
        if kind in self.KEEP:
            super().append(kind,**record)
        else:
            self.counts[kind]+=1
