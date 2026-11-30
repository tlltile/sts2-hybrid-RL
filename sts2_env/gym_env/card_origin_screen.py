"""Fast rejection of a necessary subset; every approval uses the full projection."""
from sts2_env.gym_env import card_coverage_protocol as p
from sts2_env.core.rng import deterministic_hash_code


class OriginScreen:
    def __init__(self):
        self.finite_contract=p.finite.contract()
        self.salts=tuple((0 if shared else 1,deterministic_hash_code(entry)) for entry,shared in p.finite.identities())
        self.salts+=((1,deterministic_hash_code('FurCoat')),(0,deterministic_hash_code('spoils_map')))

    def candidate(self,external,history,hard,owners,owner):
        def bad(v):
            return v in history or v in hard or p.protected(v) or p.opened(v) or (str(v) in owners and owners[str(v)]!=owner)
        def witness(v,family,index=None):
            return dict(value=v,family=family,manager_index=index,historical=v in history,hard=v in hard,
                protected=p.protected(v),opened=p.opened(v),previous_owner=owners.get(str(v)))
        if bad(external):return None,witness(external,'external')
        native=p.native_origin(external);base=deterministic_hash_code(str(native))
        known={external,native}|p.candidate_streams(native)|{(base+offset+salt)&0xffffffff for offset,salt in self.salts}
        for v in sorted(known):
            if bad(v):return None,witness(v,'static-or-finite')
        generator=p._DotNetCompatRandom(p._to_int32(p.named_seed(native+9999)))
        for index in range(1,p.MANAGER_OUTPUTS+1):
            v=int(generator.get_sample_for_large_range()*(p.INT_MAX+1))
            if bad(v):return None,witness(v,'manager',index)
        # No acceptance relies on the early filter: original complete function
        # and every restriction run again, including current source fingerprints.
        streams=p.projected(external)
        conflicts=p.stream_conflicts(streams,history,hard,owners,owner)
        if conflicts:return None,witness(conflicts[0],'full-composite')
        return streams,None
