"""Exercise the staged writer, not synthetic scores as quality evidence."""
import asyncio
from copy import deepcopy
from types import SimpleNamespace
import pytest

from ai_marketing_api import operator_steps as steps
from ai_marketing_api.operator_runtime import OperatorRegistry
from tests.ai_marketing_api.test_personal_self_review_preservation import fixture


@pytest.mark.parametrize('obey_budget', [True, False])
def test_actual_adaptation_receives_character_budget_but_never_truncates_provider_text(monkeypatch, obey_budget):
    request,_ = fixture()
    request = request.model_copy(update={'self_review_source':None})
    monkeypatch.setattr(steps,'server_stage_route',lambda _: {'model':'synthetic-stage'})
    received=[]
    opinion='我的判断是，保留原稿便于比较；若先覆盖，核对时还得找回旧版。'
    if not obey_budget:
        opinion += '我的判断是，核对需要依据，确认前应保留比较空间。' * 4
    async def model(system,body,_fallback,**_kwargs):
        refs=[{'block_ref':r['block_ref']} for r in body['canonical_block_registry']]
        contract=body['stage_writer_contract']
        if contract['step']=='draft_master':
            assert 'short_form_budget' not in contract
            return {'_model':'synthetic-writer','master_title':'审核工具的取舍',
                'blocks':[*refs,{'kind':'opinion','text':opinion,'evidence_ids':[]}],'platform_variants':[]}
        budget=contract['short_form_budget']
        anchor=next(r for r in body['canonical_block_registry'] if r['block_ref']==budget['required_fact_ref'])
        assert anchor['claim_id']=='claim-1' and anchor['required'] is True
        assert budget['max_authored_characters']+len(anchor['text'])+2==120
        assert '120 characters' in system and str(budget['max_authored_characters'])+' characters' in system
        assert len(body['canonical_block_registry'])==len(refs)  # Evidence is not rewritten or deleted.
        received.append(deepcopy(body))
        return {'_model':'synthetic-writer','platform_variants':[{'platform':'wechat_moments',
            'title':'审核工具：原稿为何要保留','blocks':[
                {'block_ref':budget['required_fact_ref']},{'kind':'opinion','text':opinion,'evidence_ids':[]}]}]}
    async def run():
        registry=OperatorRegistry()
        master=await steps.run_editorial_step(registry,'personal_ip','draft_master',steps.EditorialStepRequest(compose=request),model)
        assert master['status']=='artifact',master
        result=await steps.run_editorial_step(registry,'personal_ip','adapt_platform',steps.EditorialStepRequest(
            compose=request,surface='wechat_moments',candidate=master['artifact'],candidate_signature=master['artifact_signature']),model)
        assert result['status']=='artifact',result
        body=result['artifact']['platform_variants'][0]['body']
        assert opinion in body  # Even an oversized reply is retained for actual validation.
        assert (len(body)<=120) is obey_budget
        assert not result['artifact'].get('quality_scorecard')
        assert result['publishable'] is False and result['requires_human_review'] is True
    asyncio.run(run())
    assert len(received)==1


@pytest.mark.parametrize('role,genre,step,surface', [
    ('industry','industry_analysis','adapt_platform','wechat_moments'),
    ('personal_ip','public_tutorial','adapt_platform','wechat_moments'),
    ('personal_ip','personal_analysis','draft_master','master'),
    ('personal_ip','personal_analysis','adapt_platform','weitoutiao'),
])
def test_budget_does_not_change_other_roles_genres_or_surfaces(role,genre,step,surface):
    body={}; request=SimpleNamespace(genre=genre)
    assert steps._personal_moments_budget(body,request,role,step,surface)==''
    assert body=={}


def test_additional_required_disclosure_is_not_removed_for_space():
    request,_=fixture(); request=request.model_copy(update={'self_review_source':None})
    body={'canonical_block_registry':[{'required':True,'claim_id':'claim-1','text':'原始事实。'},
        {'required':True,'claim_id':None,'text':'必须披露。'}]}
    original=deepcopy(body)
    assert steps._personal_moments_budget(body,request,'personal_ip','adapt_platform','wechat_moments')==''
    assert body==original
