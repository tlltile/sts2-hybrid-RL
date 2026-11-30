"""Bounded token-aware diagnostics. Does not change historical replay tools.

Integrity snapshots can include private RNG state; they are NEVER policy inputs.
Receipts resolve current semantic tokens, never recorded internal transport IDs.
"""
import json
from sts2_env.gym_env.boss_prefix import state_record
from sts2_env.gym_env.decision_diagnostics import digest
from sts2_env.gym_env.shop_event_actions import MenuToken
from sts2_env.gym_env.state_aware_shop_event import StrategyDecision, canonical
from sts2_env.gym_env.decision_diagnostics import stable_public


def serial(value):
    return json.loads(json.dumps(stable_public(value),default=lambda x:x.tolist()))


def decision_record(decision):
    token=isinstance(decision.action,MenuToken)
    return dict(kind='token' if token else 'legacy',source=decision.source,
        command=json.loads(decision.action.command_json) if token else decision.action,
        context_sha256=decision.action.context_sha256 if token else None,
        explanation=decision.explanation)


def take_recorded(env, controller, obs, decision):
    before=state_record(env)
    result=controller.step(env,decision)
    next_obs,reward,done,truncated,info=result
    record=dict(decision=decision_record(decision),before=before,after=state_record(env),
        observation_sha256=digest(obs.tolist()),next_observation_sha256=digest(next_obs.tolist()),
        reward=reward,terminated=done,truncated=truncated,
        terminal_info={k:v for k,v in info.items() if k!='strategic_action_receipt'},
        transition=info.get('strategic_action_receipt'))
    return result,serial(record)


def replay_records(factory, controller_factory, records, *, decisions):
    """factory returns fresh (env,obs); decisions=False resolves recorded commands.

    Both modes compare full decision/explanation, state, RNG and terminal receipts.
    Semantic mode uses recorded explanation (not evidence of decision recomputation).
    """
    env,obs=factory(); controller=controller_factory(); verified=[]
    try:
        for expected in records:
            row=expected['decision']
            if decisions:
                decision=controller.choose(env,obs)
            elif row['kind']=='legacy':
                decision=StrategyDecision(row['command'],row['source'],canonical(row['explanation']))
            else:
                menu=env.menu()
                options=[o for o in menu.options if o.enabled and o.native_action==row['command']
                         and o.token.context_sha256==row['context_sha256']]
                if len(options)!=1: raise ValueError('No unique matching fresh semantic token')
                decision=StrategyDecision(options[0].token,row['source'],canonical(row['explanation']))
            result,actual=take_recorded(env,controller,obs,decision)
            if actual!=expected: raise AssertionError('Token replay state/command/RNG/terminal mismatch')
            obs=result[0]; verified.append(digest(actual))
        return dict(passed=True,mode='decision' if decisions else 'semantic',steps=len(records),
                    transcript_sha256=digest(records),step_sha256=verified)
    finally:
        env.close()
