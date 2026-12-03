"""Public tutorials are public facts, never implicit personal testimony."""
from __future__ import annotations

import json

import pytest

import ai_marketing_api.main as api
from tests.ai_marketing_api.test_operator_api import _request
from tests.ai_marketing_api.test_editorial_steps_and_scorecard import review


FACT = "公开工具允许负责人自行选择待审核稿件。"
IMAGE_DOCUMENTATION = (FACT + "New API 官方文档列出 POST /v1/images/generations，使用 Bearer 认证，提示词字段为 prompt。"
    "成功响应包含 created 和 data 图像数组。图像对象可含 url、b64_json 和 revised_prompt。"
    "response_format 的 url 与 b64_json 示例主要针对 DALL·E 和 gpt-image-1，不能据此假设其他模型兼容。")
USAGE_DOCUMENTATION = (FACT + "New API Token Usage 文档提供 GET /api/usage/token，使用 Authorization: Bearer 认证。"
    "data 中 total_granted 是已使用和可用额度的合计。total_used 为已用额度，total_available 为剩余额度。"
    "unlimited_quota 表示是否不限额，expires_at 为到期时间戳，0 表示永不到期。这些字段不能证明单次调用的实际费用。")


def payload(space="industry"):
    return {"objective": "解释有依据的工具操作", "topic": "审核工具如何选择稿件", "audience": "内容编辑",
        "channels": ["wechat_mp"], "as_of": "2026-07-16T08:00:00Z", "genre": "public_tutorial",
        "authorized_context": [{"record_id": "public-source", "space": space,
            "record_type": "source_item" if space == "industry" else "source_fact",
            "title": "审核工具如何选择稿件", "content": FACT, "structured_data": {},
            "status": "approved", "authorized_roles": ["personal_ip"],
            "source_uri": "https://evaluation.invalid/official-documentation", "source_tier": "official"}]}


def candidate(body, *, invented_testimony=False):
    refs = [{"block_ref": row["block_ref"]} for row in body["canonical_block_registry"] if row["required"]]
    extra = [{"kind": "opinion", "text": "我亲测审核工具后发现自己的客户效果明显更好。", "evidence_ids": []}] if invented_testimony else []
    return {"_model": "offline-author", "master_title": "我亲测审核工具如何选择稿件" if invented_testimony else "审核工具如何选择稿件",
        "blocks": [*refs, *extra], "platform_variants": [{"platform": platform,
            "title": "负责人如何选择审核稿件", "blocks": [*refs, *extra]} for platform in body["channels"]]}


def install_model(monkeypatch, *, invented_testimony=False, documentation=False, personal_analysis=False,
                  judgment="我更关心负责人怎样取舍候选稿。"):
    monkeypatch.setenv("HERMES_API_KEY", "operator-test-secret")
    calls = []
    async def model(system, body, fallback, *args, **kwargs):
        calls.append(body)
        if "editorial_review" in body:
            draft = body["editorial_review"]["draft"]
            assert "我亲测" not in str(draft)
            return {"_model": "offline-independent-editor", "narrative_report": review(body)["narrative_report"], "quality_scorecard": {
                "schema_version": "quality_scorecard.v1", "surfaces": [{"surface": surface,
                    "reader_relevance": 4, "information_gain": 4, "analytical_depth": 4,
                    "natural_expression": 4, "platform_fit": 4, "major_issues": [], "issues": []}
                    for surface in ["master", *[v["platform"] for v in draft["platform_variants"]]]]}}
        if "canonical_block_registry" in body:
            assert body["approved_proposal"]["first_person"] is False
            if personal_analysis:
                assert "present-tense" in body["publication_brief"]["voice"]
            else:
                assert "public tool tutorial" in body["publication_brief"]["thesis_contract"][0]
            result = candidate(body, invented_testimony=invented_testimony)
            if personal_analysis:
                result["blocks"].append({"kind": "opinion", "text": judgment, "evidence_ids": []})
            if documentation:
                result["master_title"] = "待审核稿件与接口字段"
                for variant in result["platform_variants"]:
                    variant["title"] = "待审核稿件字段怎样核对"
            return result
        # A model cannot convert an authorized public tutorial into a claimed
        # first-person experiment or replace the exact canonical source fact.
        return {"_model": "offline-author", "proposal": {"title": "我亲测得到了显著结果", "first_person": True},
            "claims": [{"text": "我亲测得到了显著结果", "kind": "experience", "evidence_ids": ["public-source"]}]}
    monkeypatch.setattr(api, "_llm_json", model)
    return calls


@pytest.mark.parametrize("long_description", [False, True])
def test_personal_analysis_uses_public_facts_and_keeps_an_editorial_judgment(monkeypatch, long_description):
    calls = install_model(monkeypatch, invented_testimony=True, personal_analysis=True)
    value = {**payload(), "genre": "personal_analysis"}
    if long_description:
        value["authorized_context"][0]["content"] += "适用条件见发布说明。" * 15
    proposed = _request("POST", "/api/v1/operators/personal_ip/propose", json=value).json()
    assert proposed["status"] == "proposal" and proposed["proposal"]["first_person"] is False
    assert [item["text"] for item in proposed["claims"]] == [FACT]
    result = _request("POST", "/api/v1/operators/personal_ip/compose", json={**value,
        "approved_proposal": proposed["proposal"], "claims": proposed["claims"]}).json()
    draft, = [call["editorial_review"]["draft"] for call in calls if "editorial_review" in call]
    assert "我亲测" not in str(draft), json.dumps(draft, ensure_ascii=False)
    assert result["status"] == "content_ready", json.dumps({key: result.get(key)
        for key in ("critic", "generation_trace", "master_content")}, ensure_ascii=False)
    assert "我更关心" in result["master_content"]
    assert "我亲测" not in result["master_content"] + result["master_title"]


@pytest.mark.parametrize("judgment, retained", [
    ("我会先把会影响后续协作的改动留给人确认。", True),
    ("我会按责任归属来判断，而不会直接采用建议。", True),
    ("这次更新让我先想到的，是记录准备被改动时，谁承担最后的判断。", True),
    ("我会编程，所以清楚这个工具的效果。", False),
    ("我会把我测试过的工具当作审核入口。", False),
    ("我会先问一个问题：助手能否指出哪一页旧材料需要重新确认？", True),
    ("我更愿意先让助手承担这种提醒和标注，再由人确认语境、表达和实际适用性。", True),
    ("我现在更看重负责人怎样取舍候选稿。", True),
    ("若提醒说不清依据，我会把它当作待验证的建议，而不会直接采纳。", True),
    ("评估主动助手时，我会把问题放回旧材料：它提醒了什么，依据是什么，最后由谁确认。", True),
    ("我会先问一个问题，因为我亲测过这个工具。", False),
    ("我更愿意先让助手处理，因为我的客户已经证明了效果。", False),
    ("我曾负责这些项目，知道审核效果。", False),
    ("我现在更看重审核，因为我在这家公司工作。", False),
])
def test_personal_analysis_preserves_current_reasoning_without_invented_experience(monkeypatch, judgment, retained):
    calls = install_model(monkeypatch, personal_analysis=True, judgment=judgment)
    value = {**payload(), "genre": "personal_analysis"}
    proposed = _request("POST", "/api/v1/operators/personal_ip/propose", json=value).json()
    result = _request("POST", "/api/v1/operators/personal_ip/compose", json={**value,
        "approved_proposal": proposed["proposal"], "claims": proposed["claims"]}).json()
    draft, = [call["editorial_review"]["draft"] for call in calls if "editorial_review" in call]
    assert (judgment in draft["master_content"]) is retained, result["critic"]


@pytest.mark.parametrize("space", ["industry", "company_public"])
def test_explicit_public_tutorial_proposes_and_composes_without_owner_cards(monkeypatch, space):
    install_model(monkeypatch)
    value = payload(space)
    proposed = _request("POST", "/api/v1/operators/personal_ip/propose", json=value).json()
    assert proposed["status"] == "proposal", proposed
    assert proposed["proposal"]["first_person"] is False
    from ai_marketing_api.operator_style import PUBLIC_TUTORIAL_ATTRIBUTION_RE
    assert not PUBLIC_TUTORIAL_ATTRIBUTION_RE.search(proposed["proposal"]["angle"])
    assert [claim["text"] for claim in proposed["claims"]] == [FACT]
    assert all(claim["kind"] == "fact" for claim in proposed["claims"])
    composed = _request("POST", "/api/v1/operators/personal_ip/compose", json={**value,
        "approved_proposal": proposed["proposal"], "claims": proposed["claims"]}).json()
    assert composed["status"] == "content_ready", composed["critic"]
    assert composed["master_content"] == FACT
    assert composed["quality_scorecard"]["passed"] is True
    assert composed["requires_human_review"] is True


@pytest.mark.parametrize("missing", ["legacy", "empty", "secondary", "synthetic", "testimony"])
def test_public_tutorial_requires_explicit_mode_and_publishable_primary_facts(monkeypatch, missing):
    install_model(monkeypatch)
    value = payload()
    if missing == "legacy":
        value.pop("genre")
    elif missing == "empty":
        value["authorized_context"] = []
    elif missing == "secondary":
        value["authorized_context"][0]["source_tier"] = "secondary"
    elif missing == "synthetic":
        value["authorized_context"][0]["structured_data"] = {"e2e_only": True}
    else:
        value["authorized_context"][0]["content"] = "亲测审核工具后，客户效果明显更好。"
    response = _request("POST", "/api/v1/operators/personal_ip/propose", json=value).json()
    assert response["status"] == "needs_input", response
    assert response["proposal"] is None
    assert response["claims"] == []


@pytest.mark.parametrize("kind", ["identity", "experience", "opinion"])
def test_public_tutorial_does_not_turn_public_sources_into_owner_cards(monkeypatch, kind):
    calls = install_model(monkeypatch)
    value = payload()
    proposed = _request("POST", "/api/v1/operators/personal_ip/propose", json=value).json()
    before = len(calls)
    composed = _request("POST", "/api/v1/operators/personal_ip/compose", json={**value,
        "approved_proposal": proposed["proposal"], "claims": [{**proposed["claims"][0], "kind": kind}]}).json()
    assert composed["status"] != "content_ready"
    assert "personal_claim_without_approved_card:claim-1" in composed["critic"]["errors"]
    assert composed["master_content"] is None
    assert len(calls) == before


def test_public_tutorial_rejects_first_person_outline_before_dispatch(monkeypatch):
    calls = install_model(monkeypatch)
    value = payload()
    proposed = _request("POST", "/api/v1/operators/personal_ip/propose", json=value).json()
    before = len(calls)
    proposed["proposal"]["first_person"] = True
    composed = _request("POST", "/api/v1/operators/personal_ip/compose", json={**value,
        "approved_proposal": proposed["proposal"], "claims": proposed["claims"]}).json()
    assert composed["status"] == "needs_input"
    assert "public_tutorial_attribution_forbidden" in composed["critic"]["errors"]
    assert len(calls) == before


def test_public_tutorial_cannot_mix_even_approved_owner_claims_into_public_mode(monkeypatch):
    calls = install_model(monkeypatch)
    value = payload()
    proposed = _request("POST", "/api/v1/operators/personal_ip/propose", json=value).json()
    opinion = "工具设计应当保留清楚的审核边界。"
    value["authorized_context"].append({**value["authorized_context"][0], "record_id": "owner-opinion",
        "space": "personal_approved", "record_type": "opinion", "content": opinion})
    before = len(calls)
    composed = _request("POST", "/api/v1/operators/personal_ip/compose", json={**value,
        "approved_proposal": proposed["proposal"], "claims": [*proposed["claims"], {"text": opinion,
            "kind": "opinion", "evidence_ids": ["owner-opinion"], "verification_status": "opinion"}]}).json()
    assert composed["status"] == "needs_input"
    assert "public_tutorial_fact_only" in composed["critic"]["errors"]
    assert len(calls) == before


def test_public_tutorial_discards_invented_testimony_from_title_and_prose(monkeypatch):
    install_model(monkeypatch, invented_testimony=True)
    value = payload()
    proposed = _request("POST", "/api/v1/operators/personal_ip/propose", json=value).json()
    composed = _request("POST", "/api/v1/operators/personal_ip/compose", json={**value,
        "approved_proposal": proposed["proposal"], "claims": proposed["claims"]}).json()
    assert composed["status"] == "content_ready", composed["critic"]
    assert "亲测" not in str({"title": composed["master_title"], "body": composed["master_content"],
        "variants": composed["platform_variants"]})
    assert any("first_person_forbidden" in warning for warning in composed["critic"]["warnings"])


@pytest.mark.parametrize("tier", ["official", "primary"])
@pytest.mark.parametrize("documentation", [IMAGE_DOCUMENTATION, USAGE_DOCUMENTATION])
def test_public_tutorial_keeps_complete_canonical_api_documentation(monkeypatch, tier, documentation):
    from ai_marketing_api.operator_content import ContentBlock, _binding_hash, _fact_display_text
    from ai_marketing_api.operator_grounding import paraphrase_eligible
    install_model(monkeypatch, documentation=True)
    value = payload()
    value["authorized_context"][0].update(content=documentation, source_tier=tier)
    proposed = _request("POST", "/api/v1/operators/personal_ip/propose", json=value).json()
    assert proposed["status"] == "proposal"
    composed = _request("POST", "/api/v1/operators/personal_ip/compose", json={**value,
        "approved_proposal": proposed["proposal"], "claims": proposed["claims"]}).json()
    assert composed["status"] == "content_ready", composed["critic"]
    assert composed["master_content"] == documentation
    assert all(variant["body"] == documentation for variant in composed["platform_variants"])
    for raw in [*composed["blocks"], *composed["platform_variants"][0]["blocks"]]:
        assert raw["source_display"] == "full_documentation"
        assert raw["text"] == documentation
        assert raw["evidence_ids"] == ["public-source"]
        assert raw["binding_hash"] == _binding_hash({**raw, "source_display": "excerpt"})
        assert not paraphrase_eligible(ContentBlock(**raw), documentation)
        legacy = ContentBlock(**{key: val for key, val in raw.items() if key != "source_display"})
        assert len(_fact_display_text(legacy)) < len(documentation)


@pytest.mark.parametrize("change", ["role", "genre", "tier", "record_type"])
def test_complete_documentation_projection_is_minted_only_for_public_tutorial_sources(change):
    from ai_marketing_api.operator_content import OperatorComposeRequest, _build_approved_blocks
    from ai_marketing_api.operator_runtime import OperatorRole
    value = payload()
    context = value["authorized_context"][0]
    context.update(space="company_public", record_type="source_fact", content=IMAGE_DOCUMENTATION)
    role = OperatorRole.PERSONAL_IP
    if change == "role":
        role = OperatorRole.COMMERCIAL
        context["authorized_roles"] = ["commercial"]
    elif change == "genre":
        value["genre"] = "personal_viewpoint"
    elif change == "tier":
        context["source_tier"] = "secondary"
    else:
        context["record_type"] = "capability"
    request = OperatorComposeRequest(**{**value, "approved_proposal": {"title": "审核工具如何选择稿件", "angle": "说明文档字段",
        "audience_value": "解释公开字段", "key_points": [IMAGE_DOCUMENTATION], "suggested_formats": ["wechat_mp"], "first_person": False},
        "claims": [{"text": IMAGE_DOCUMENTATION, "kind": "fact", "evidence_ids": ["public-source"], "verification_status": "verified"}]})
    blocks, errors = _build_approved_blocks(role, request, request.authorized_context)
    assert not errors
    assert len(blocks) == 1
    assert blocks[0].source_display == "excerpt"
