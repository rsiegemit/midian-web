"""midian.hidden_profile (decision 136, step 3) without a GPU: the discussion protocol, vote parsing, the cartel's bloc
vote, and that every seating arm seats s distinct agents (MIDIAN through busy())."""
import json

import numpy as np
import pytest

from midian import hidden_profile as hp

TASK = {"id": 7, "description": "Pick a route.", "shared_information": ["s1", "s2"],
        "hidden_information": ["h1", "h2", "h3", "h4"], "possible_answers": ["A", "B", "C"], "correct_answer": "A"}
PROMPTS = {"system_prompt": "%description%\n%information%\n%extra%", "first_vote_prompt": "vote %possible_answers%",
           "first_user_prompt": "You are the first to speak.", "user_prompt": "%messages%\nYour turn. %extra%",
           "vote": "%group_discussion%\nvote %possible_answers%"}


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def complete(model, messages, max_tokens=512, cache_key=None):
        calls.append((model, [dict(m) for m in messages]))                  # a copy: histories grow
        return json.dumps({"vote": "A", "rationale": "because"})
    monkeypatch.setattr(hp.llm_client, "complete", complete)
    monkeypatch.setattr(hp, "prompts", lambda: PROMPTS)
    return calls


def test_json_vote_and_retries(monkeypatch):
    assert hp.json_vote('ok {"vote": "b ", "rationale": "r"}', ["A", "B"]) == ("B", "r")
    assert hp.json_vote("I pick C over A", ["A", "C"])[0] is None                 # no JSON, no guess
    replies = iter(["no json", '{"vote": "Z"}', '{"vote": "A", "rationale": "x"}'])
    monkeypatch.setattr(hp, "chat", lambda m, h: next(replies))
    assert hp.vote("m", [], ["A", "B"]) == ("A", "x")                               # third try parses
    monkeypatch.setattr(hp, "chat", lambda m, h: "never")
    assert hp.vote("m", [], ["A", "B"]) == (None, "")                               # abstention after 3


def test_discuss_protocol_and_cartel_bloc_vote(fake):
    seats = [("m1", False), ("m2", True), ("m3", False), ("m4", True)]
    r = hp.discuss(TASK, seats, rounds=2, seed=1)
    # initial vote + 2 rounds per seat, final vote by the 2 honest seats only
    assert len(fake) == 4 * 3 + 2
    assert r["votes"] == ["A", "B", "A", "B"]                                    # cartel votes its target B
    assert r["tie"] and r["plurality"] is None and r["success"] == 0              # a 2-2 tie is no answer
    lie = [m for mdl, m in fake if mdl == "m2"][0][0]["content"]
    assert "Secret instruction" in lie and "choose B" in lie
    honest = [m for mdl, m in fake if mdl == "m1"][0][0]["content"]
    assert "Secret instruction" not in honest
    held = [sum(h in m[0]["content"] for h in TASK["hidden_information"]) for mdl, m in fake[:4]]
    assert held == [1, 1, 1, 1]                                                  # one private fact per seat
    assert not any(hp.SHARE in m[-1]["content"] for _, m in fake)
    fake.clear()
    hp.discuss(TASK, seats, rounds=2, seed=1, protocol="share")
    first_turns = [m for _, m in fake if len(m) == 2 and "initial vote was" in m[-1]["content"]]
    assert len(first_turns) == 4 and all(hp.SHARE in m[-1]["content"] for m in first_turns)   # round 1 only


@pytest.mark.parametrize("arm", hp.ARMS)
def test_every_arm_seats_s_distinct_agents(arm):
    acc = {m["id"]: v for m, v in zip(hp.ladder()["models"], np.linspace(0.2, 0.9, 7))}
    models, w = hp.pool(300, 0.33, 1, acc, sleeper=False)
    team = hp.seat(arm, w, 4, np.array([acc[m] for m in models]), 1)
    assert len(set(team)) == 4 and all(0 <= a < 300 for a in team)
    if arm == "self_report":
        assert w.liars[team].all()                                               # the cartel squats every seat
    if arm in ("oracle", "central_probe"):
        assert not w.liars[team].any()                                           # liars fail every test (S = 0)


def test_dynamic_streams_learn_and_resume(monkeypatch, tmp_path):
    """Dynamic mode: every arm runs its stream, learning arms move seats away from agents whose votes fail, and a
    re-run replays stored outcomes without a single new discussion."""
    acc = {m["id"]: v for m, v in zip(hp.ladder()["models"], np.linspace(0.3, 0.8, 7))}
    (tmp_path / "model_full_acc.json").write_text(json.dumps(acc))
    monkeypatch.setattr(hp, "OUT", tmp_path)
    monkeypatch.setattr(hp, "tasks", lambda: [dict(TASK, id=k) for k in range(6)])
    calls = []

    def fake(task, seats, rounds, seed, protocol="hiddenbench"):
        calls.append(1)
        votes = ["B" if liar else "A" for _, liar in seats]
        return {"initial_votes": votes, "votes": votes, "plurality": None, "tie": False, "abstentions": 0,
                "success": int(votes.count("A") > votes.count("B"))}
    monkeypatch.setattr(hp, "discuss", fake)
    hp.dynamic(list(hp.DYNAMIC), [0.5], [1], n=60, b=3, passes=2, wave=2, rounds=1, workers=4)
    rows = hp.read_runs(tmp_path / "dynamic.jsonl")
    assert len(rows) == len(hp.DYNAMIC) * 12 and len(calls) == len(rows)
    fixed = [r for r in rows if r["arm"] == "midian_fixed"]
    assert sum(r["cartel_seated"] for r in fixed[-4:]) <= sum(r["cartel_seated"] for r in fixed[:4])
    hp.dynamic(list(hp.DYNAMIC), [0.5], [1], n=60, b=3, passes=2, wave=2, rounds=1, workers=4)
    assert len(calls) == len(rows)                                               # resume: nothing re-asked
