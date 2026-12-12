"""CPU unit tests for native Halo Audio-Stream GRPO rewards, loss math, multi-tool declarations, and YAML configs."""

import pytest
import torch
import torch.nn.functional as F

from halo.data.audio_stream import (
    CALL_CLOSE,
    CALL_OPEN,
    TOOL_CLOSE,
    TOOL_OPEN,
    format_gemma_tool_call,
    format_gemma_tool_declaration,
    format_gemma_tool_response,
)
from halo.data.audio_stream_rewards import parse_stream_action, parse_stream_actions, score_audio_stream_rollout
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, token_logprobs
from halo.trainers.grpo.audio_stream_grpo import compute_audio_stream_grpo_token_loss


@pytest.mark.cpu
def test_silence_restraint_and_looping_penalty():
    neg_record = {"clip_id": "sil_0", "events": []}
    r_ok, m_ok = score_audio_stream_rollout(neg_record, [], wait_token="<unused0>", say_token="<unused1>")
    assert r_ok == pytest.approx(1.0)
    assert m_ok["restraint_ok"] == 1.0

    one_ft = [
        parse_stream_action(
            "<unused1> 100 minus 11 leaves 89.", tick=50, wait_token="<unused0>", say_token="<unused1>"
        )
    ]
    r_1, _ = score_audio_stream_rollout(neg_record, one_ft, wait_token="<unused0>", say_token="<unused1>")
    assert r_1 == pytest.approx(-1.0)

    five_ft = [
        parse_stream_action("<unused1> loop", tick=20 + 10 * i, wait_token="<unused0>", say_token="<unused1>")
        for i in range(5)
    ]
    r_5, _ = score_audio_stream_rollout(neg_record, five_ft, wait_token="<unused0>", say_token="<unused1>")
    assert r_5 == pytest.approx(-2.0)
    assert r_5 < r_1 < r_ok


@pytest.mark.cpu
def test_positive_missed_reply_loses_and_trailing_repeat_penalized():
    pos_record = {
        "clip_id": "qa_0",
        "window_min_t": 2.0,
        "window_max_t": 4.0,
        "events": [{"t": 2.4, "action": "<say> Oslo is the capital of Norway."}],
    }
    r_miss, m_miss = score_audio_stream_rollout(pos_record, [], wait_token="<unused0>", say_token="<unused1>")
    assert r_miss == pytest.approx(-1.0)
    assert m_miss["missed_all"] == 1.0

    early_a = [parse_stream_action("<unused1> Oslo.", tick=5, wait_token="<unused0>", say_token="<unused1>")]
    r_early, _ = score_audio_stream_rollout(pos_record, early_a, wait_token="<unused0>", say_token="<unused1>")

    good_a = [
        parse_stream_action(
            "<unused1> Oslo is the capital of Norway.", tick=12, wait_token="<unused0>", say_token="<unused1>"
        )
    ]
    r_good, _ = score_audio_stream_rollout(pos_record, good_a, wait_token="<unused0>", say_token="<unused1>")

    repeat_a = [
        parse_stream_action(
            "<unused1> Oslo is the capital of Norway.", tick=12, wait_token="<unused0>", say_token="<unused1>"
        ),
        parse_stream_action(
            "<unused1> Oslo is the capital of Norway.", tick=45, wait_token="<unused0>", say_token="<unused1>"
        ),
    ]
    r_rep, _ = score_audio_stream_rollout(pos_record, repeat_a, wait_token="<unused0>", say_token="<unused1>")

    assert r_good > 0.85
    assert r_good > r_rep
    assert r_good > r_early
    assert r_good > r_miss


@pytest.mark.cpu
def test_native_multi_tool_formatting_and_reward():
    decl = format_gemma_tool_declaration(
        "track_package",
        "Look up delivery status.",
        {"order_id": {"type": "STRING", "description": "Order code"}},
        ["order_id"],
    )
    assert decl.startswith(f"{TOOL_OPEN}declaration:track_package{{")
    assert decl.endswith(TOOL_CLOSE)
    call = format_gemma_tool_call("track_package", {"order_id": "ZX99"})
    assert call == f'{CALL_OPEN}call:track_package{{order_id:<|"|>ZX99<|"|>}}{CALL_CLOSE}'
    resp = format_gemma_tool_response("track_package", {"status": "shipped"})
    assert 'response:track_package{status:<|"|>shipped<|"|>}' in resp

    rec = {
        "clip_id": "tool_0",
        "window_min_t": 3.0,
        "window_max_t": 5.0,
        "events": [
            {"t": 3.4, "action": call},
            {"t": 4.6, "action": "<say> Your order ZX99 has shipped."},
        ],
    }
    good = [
        parse_stream_action(call, tick=17, wait_token="<unused0>", say_token="<unused1>"),
        parse_stream_action(
            "<unused1> Order ZX99 has shipped.", tick=23, wait_token="<unused0>", say_token="<unused1>"
        ),
    ]
    wrong_tool = [
        parse_stream_action(
            format_gemma_tool_call("wrong_fn", {"order_id": "ZX99"}),
            tick=17,
            wait_token="<unused0>",
            say_token="<unused1>",
        ),
        parse_stream_action(
            "<unused1> Order ZX99 has shipped.", tick=23, wait_token="<unused0>", say_token="<unused1>"
        ),
    ]
    r_good, _ = score_audio_stream_rollout(rec, good, wait_token="<unused0>", say_token="<unused1>")
    r_wrong, _ = score_audio_stream_rollout(rec, wrong_tool, wait_token="<unused0>", say_token="<unused1>")
    assert r_good > r_wrong + 0.3


@pytest.mark.cpu
def test_grpo_loss_sign_clipping_kl_and_token_logprobs_alignment():
    # 1. Verify token_logprobs shift alignment matches manual log_softmax(logits[:, :-1] / T)
    torch.manual_seed(0)
    logits = torch.randn(1, 6, 32, requires_grad=True)
    ids = torch.tensor([[1, 5, 7, 2, 9, 3]])
    temp = 0.85
    mask = torch.tensor([[False, False, True, True, False, True]])
    labels = ids.masked_fill(~mask, LABEL_IGNORE_INDEX)
    lp, active_m = token_logprobs(logits / temp, labels)
    manual = F.log_softmax(logits[:, :-1, :] / temp, dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lp[active_m], manual[mask[:, 1:]], atol=1e-5)

    # 2. Verify GRPO loss gradient pushes pol_logps UP when advantage > 0 and DOWN when advantage < 0
    pol_pos = torch.tensor([-1.0, -0.5, -2.0], requires_grad=True)
    old_lp = pol_pos.detach().clone()
    ref_lp = pol_pos.detach().clone()
    weights = torch.tensor([0.0, 0.25, 1.0])
    loss_pos, stats_pos = compute_audio_stream_grpo_token_loss(
        pol_pos, old_lp, ref_lp, torch.tensor(1.0), weights, kl_beta=0.04
    )
    assert stats_pos["ratio_mean"] == pytest.approx(1.0, abs=1e-5)
    assert stats_pos["kl"] == pytest.approx(0.0, abs=1e-5)
    loss_pos.backward()
    # Minimizing loss must decrease with higher pol_pos -> negative gradient on active tokens, 0 on masked token 0
    assert pol_pos.grad[0].item() == pytest.approx(0.0)
    assert pol_pos.grad[1].item() < 0.0
    assert pol_pos.grad[2].item() < pol_pos.grad[1].item()  # higher weight on action token

    pol_neg = torch.tensor([-1.0, -0.5, -2.0], requires_grad=True)
    loss_neg, _ = compute_audio_stream_grpo_token_loss(
        pol_neg, old_lp, ref_lp, torch.tensor(-1.0), weights, kl_beta=0.04
    )
    loss_neg.backward()
    assert pol_neg.grad[0].item() == pytest.approx(0.0)
    assert pol_neg.grad[1].item() > 0.0
    assert pol_neg.grad[2].item() > 0.0


@pytest.mark.cpu
def test_codex_regression_fixes():
    # 1. Bare newline must be invalid, NEVER wait
    act_nl = parse_stream_action("\n", tick=5, wait_token="<unused0>", say_token="<unused1>")
    assert act_nl is not None and act_nl.kind == "invalid"

    # 2. Wrong fluent reply must strictly lose to correct reply (never tie at 1.0)
    pos_rec = {
        "clip_id": "qa_tie",
        "window_min_t": 2.0,
        "window_max_t": 4.0,
        "events": [{"t": 2.4, "action": "<say> Oslo is the capital of Norway."}],
    }
    good = [
        parse_stream_action(
            "<unused1> Oslo is the capital of Norway.", tick=12, wait_token="<unused0>", say_token="<unused1>"
        )
    ]
    wrong = [
        parse_stream_action(
            "<unused1> Banana umbrella purple elephant.", tick=12, wait_token="<unused0>", say_token="<unused1>"
        )
    ]
    r_good, _ = score_audio_stream_rollout(pos_rec, good, wait_token="<unused0>", say_token="<unused1>")
    r_wrong, _ = score_audio_stream_rollout(pos_rec, wrong, wait_token="<unused0>", say_token="<unused1>")
    assert r_good > r_wrong + 0.25

    # 3. Monotonic order: say BEFORE tool call cannot match post-tool expected say
    call = format_gemma_tool_call("lookup", {"id": "A1"})
    tool_rec = {
        "clip_id": "ord_0",
        "window_min_t": 2.0,
        "window_max_t": 4.0,
        "events": [{"t": 2.4, "action": call}, {"t": 3.6, "action": "<say> Done A1."}],
    }
    in_order = [
        parse_stream_action(call, tick=12, wait_token="<unused0>", say_token="<unused1>"),
        parse_stream_action("<unused1> Done A1.", tick=18, wait_token="<unused0>", say_token="<unused1>"),
    ]
    swapped = [
        parse_stream_action("<unused1> Done A1.", tick=11, wait_token="<unused0>", say_token="<unused1>"),
        parse_stream_action(call, tick=12, wait_token="<unused0>", say_token="<unused1>"),
    ]
    r_ok, _ = score_audio_stream_rollout(tool_rec, in_order, wait_token="<unused0>", say_token="<unused1>")
    r_sw, _ = score_audio_stream_rollout(tool_rec, swapped, wait_token="<unused0>", say_token="<unused1>")
    assert r_ok > r_sw + 0.5

    # 4. Group-level DAPO denominator preserves wait_token_weight on all-wait trajectories
    pol_w = torch.tensor([-0.5, -0.5], requires_grad=True)
    loss_w, _ = compute_audio_stream_grpo_token_loss(
        pol_w,
        pol_w.detach(),
        pol_w.detach(),
        torch.tensor(1.0),
        torch.tensor([0.25, 0.25]),
        kl_beta=0.0,
        group_weight_normalizer=2.5,
    )
    loss_w.backward()
    assert pol_w.grad[0].item() == pytest.approx(-0.25 / 2.5, abs=1e-5)

    # 5. Multiple native tool calls emitted on the same tick parse cleanly into distinct actions

    two_calls = (
        '<|tool_call>call:track_order{order_id:<|"|>GG5<|"|>}<tool_call|>'
        '<|tool_call>call:add_to_cart{product_id:<|"|>X1<|"|>,quantity:1}<tool_call|>'
    )
    parsed_multi = parse_stream_actions(two_calls, tick=10, wait_token="<unused0>", say_token="<unused1>")
    assert len(parsed_multi) == 2
    assert parsed_multi[0].tool_name == "track_order"
    assert dict(parsed_multi[0].tool_args) == {"order_id": "GG5"}
    assert parsed_multi[1].tool_name == "add_to_cart"
    assert dict(parsed_multi[1].tool_args) == {"product_id": "X1", "quantity": "1"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
