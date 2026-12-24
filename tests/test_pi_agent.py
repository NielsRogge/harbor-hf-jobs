"""The reasoning effort in the Pi config that harbor_hf/pi_agent.py writes."""
import pytest

from harbor_hf.pi_agent import PROVIDER, PreinstalledPi


def _config(tmp_path, effort):
    agent = PreinstalledPi(logs_dir=tmp_path, model_name="hfrelay/m", model_id="m",
                           base_url="http://127.0.0.1:1/v1", effort=effort)
    models, _, thinking = agent._config()
    provider = models["providers"][PROVIDER]
    return provider["models"][0], provider["compat"], thinking


# Pi (seen in 1.10.0) lowers xhigh to high unless the model's thinkingLevelMap has an entry for it.
@pytest.mark.parametrize("effort, sent", [("xhigh", "xhigh"), ("XHIGH", "xhigh"), ("max", "max")])
def test_top_efforts_are_mapped(tmp_path, effort, sent):
    model, compat, thinking = _config(tmp_path, effort)
    assert thinking == "xhigh"
    assert model["thinkingLevelMap"] == {"xhigh": sent}
    assert "supportsReasoningEffort" not in compat


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_standard_efforts_need_no_map(tmp_path, effort):
    model, _, thinking = _config(tmp_path, effort)
    assert thinking == effort
    assert "thinkingLevelMap" not in model


@pytest.mark.parametrize("effort", ["", "default"])
def test_default_sends_no_effort(tmp_path, effort):
    model, compat, thinking = _config(tmp_path, effort)
    assert thinking is None
    assert compat["supportsReasoningEffort"] is False
    assert "thinkingLevelMap" not in model
