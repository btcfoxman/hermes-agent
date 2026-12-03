"""Short public analysis selects evidence without changing its authority."""
import json
import pytest

import ai_marketing_api.main as api
from tests.ai_marketing_api.test_operator_api import _request
from tests.ai_marketing_api.test_personal_public_tutorial import payload
from tests.ai_marketing_api.test_editorial_steps_and_scorecard import review


@pytest.mark.parametrize("genre", ["personal_analysis", "public_tutorial"])
@pytest.mark.parametrize("selected_detail", [False, True])
def test_short_selection_keeps_anchor_and_explicit_details_without_long_pool(monkeypatch, genre, selected_detail):
    facts = ["审核工具公开了待审稿件的选择方式。", "审核工具保留稿件的修改记录。",
             "审核工具允许负责人退回稿件。", "审核工具在确认之后执行修改。"]
    value = {**payload(), "genre": genre, "channels": ["wechat_mp", "wechat_moments", "weitoutiao"]}
    source = value["authorized_context"][0]
    value["authorized_context"] = [{**source, "record_id": f"source-{i}", "content": fact}
                                    for i, fact in enumerate(facts)]
    value["approved_proposal"] = {"title": "审核工具怎样选择稿件", "angle": "解释审核选择",
        "audience_value": "理解审核选择的依据", "key_points": facts,
        "suggested_formats": value["channels"], "first_person": False}
    value["claims"] = [{"text": fact, "kind": "fact", "evidence_ids": [f"source-{i}"],
                        "verification_status": "verified"} for i, fact in enumerate(facts)]
    reviewed = []

    async def model(system, body, fallback, *args, **kwargs):
        if "editorial_review" in body:
            reviewed.append(body["editorial_review"]["draft"])
            # Transport fixture only; these scores are not semantic acceptance.
            return {"_model": "offline-reader", **review(body)}
        registry = [b for b in body["canonical_block_registry"] if b["claim_id"]]
        assert len(registry) == len(facts)
        if genre == "personal_analysis":
            assert "wechat_moments" in registry[0]["required_on_surfaces"]
            assert "wechat_moments" not in registry[1]["required_on_surfaces"]
            assert "wechat_mp" in registry[1]["required_on_surfaces"]
        refs = [{"block_ref": b["block_ref"]} for b in registry]
        opinion = {"kind": "opinion", "text": "选择前保留比较空间，才能看清取舍。", "evidence_ids": []}
        # Deliberately omit the anchor on short surfaces: the server restores it.
        short = [refs[1], opinion] if selected_detail else [opinion]
        titles = {"wechat_mp": "审核工具：选择之前怎样比较", "wechat_moments": "审核工具里的取舍",
                  "weitoutiao": "审核工具保留什么判断空间"}
        return {"_model": "offline-writer", "master_title": value["approved_proposal"]["title"],
            "blocks": [refs[0], opinion], "platform_variants": [{"platform": channel,
                "title": titles[channel], "blocks": [refs[0], opinion] if channel == "wechat_mp" else short}
                for channel in value["channels"]]}

    monkeypatch.setenv("HERMES_API_KEY", "operator-test-secret")
    monkeypatch.setattr(api, "_llm_json", model)
    result = _request("POST", "/api/v1/operators/personal_ip/compose", json=value).json()
    assert reviewed, json.dumps({key: result.get(key) for key in ("critic", "generation_trace")}, ensure_ascii=False)
    draft = reviewed[-1]
    assert all(fact in draft["master_content"] for fact in facts)
    by_surface = {v["platform"]: v["body"] for v in draft["platform_variants"]}
    assert all(fact in by_surface["wechat_mp"] for fact in facts)
    for surface in ("wechat_moments", "weitoutiao"):
        assert facts[0] in by_surface[surface]
        assert "选择前保留比较空间" in by_surface[surface]
        if genre == "personal_analysis":
            assert (facts[1] in by_surface[surface]) == selected_detail
            assert not any(fact in by_surface[surface] for fact in facts[2:])
        else:
            assert all(fact in by_surface[surface] for fact in facts)
