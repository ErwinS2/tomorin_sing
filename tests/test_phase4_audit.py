"""Exercise the audit's rejection paths without loading singer checkpoints."""
import pytest
import torch

from training import phase4_audit as audit


def small_model():
    init, state = ({"g": [["body"], ["air.taps"]], "d": [["disc"]]}, {},
                   {"air.taps": torch.zeros(2)}), dict(epoch=1, steps=55)
    for kind, groups in init[0].items():
        opt = state["o" + kind] = dict(state={}, param_groups=[])
        model = state[kind] = {}
        for i, (name,) in enumerate(groups):
            model[name] = torch.ones(2)
            opt["param_groups"].append(dict(lr=audit.LR*(5 if i else 1), betas=(.8, .99), params=[i]))
            opt["state"][i] = dict(step=torch.tensor(55.), exp_avg=torch.ones(2), exp_avg_sq=torch.ones(2))
        init[1][kind] = {k: v.shape for k, v in model.items()}
    export = dict(config=audit.pt.CONFIG, factors=list(audit.pt.FACTORS), sr="40k", epoch=1, steps=55,
                  performance_version=audit.pt.VERSION, weight={k: v.half() for k, v in state["g"].items()})
    return state, export, init


def test_reject_untrained_parameters_or_missing_optimizer_evidence():
    state, export, init = small_model()
    assert audit.check_weights(state, export, init)["air.taps"] > 0
    init[2]["air.taps"].fill_(1)
    with pytest.raises(ValueError, match="有效更新"):
        audit.check_weights(state, export, init)
    init[2]["air.taps"].zero_()
    state["og"]["state"][1]["exp_avg_sq"].zero_()
    with pytest.raises(ValueError, match="有效更新"):
        audit.check_weights(state, export, init)


def test_reject_export_or_optimizer_from_another_step():
    state, export, init = small_model()
    export["weight"]["body"].zero_()
    with pytest.raises(ValueError, match="半精度导出"):
        audit.check_weights(state, export, init)
    export["weight"]["body"].fill_(1)
    state["od"]["state"][0]["step"].sub_(1)
    with pytest.raises(ValueError, match="步数"):
        audit.check_weights(state, export, init)


def test_interim_accepts_later_progress_but_never_qualifies_as_final(monkeypatch):
    n = audit.pt.SEGMENT
    history = {"test.npz": torch.ones((2, n), dtype=torch.int32)}
    coverage = audit.WindowHistory(n, history).summary()
    stats = dict.fromkeys("loss_g loss_d attack slope burst region air voiced effort gaps".split(), .1)
    row = dict(epoch=1, steps=1, mean=stats, coverage=coverage)
    monkeypatch.setattr(audit, "read", lambda _: [row, {"epoch": 2}])
    done = dict(epoch=1, steps=1, config_sha=audit.CONFIG_SHA)
    state = dict(**done, records=[row], history=history)
    lengths = {"test.npz": n}
    assert audit.check_steps(state, done, lengths, True) == coverage
    with pytest.raises(ValueError, match="轮次"):
        audit.check_steps(state, done, lengths, False)
    history["test.npz"][0, 0] = 0
    with pytest.raises(ValueError, match="采样覆盖异常"):
        audit.check_steps(state, done, lengths, True)
