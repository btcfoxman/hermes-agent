"""Synthetic transport tests; no fixture score is evidence of article quality."""
import asyncio
from copy import deepcopy
import hashlib
import json
import pytest
from pydantic import ValidationError
from ai_marketing_api import operator_steps as steps
from ai_marketing_api.operator_content import OperatorComposeRequest, content_request_payload
from ai_marketing_api.operator_runtime import OperatorRegistry, ContextAuthorizationError
from tests.ai_marketing_api.test_operator_content_runtime import _run
from tests.ai_marketing_api.test_personal_public_tutorial import payload, FACT
from tests.ai_marketing_api.test_self_review_source import seal
from tests.ai_marketing_api.test_editorial_steps_and_scorecard import review

OLD = '我的判断是，选择之前应保留比较空间。'
NEW = '我的判断是，未解决的问题应先核对，再决定是否采用。'

def fixture():
    value = {**payload(), 'genre': 'personal_analysis',
        'channels': ['wechat_mp', 'wechat_moments', 'weitoutiao']}
    value['approved_proposal'] = {'title': '审核工具如何选择稿件', 'angle': '理解审核选择',
        'audience_value': '明确比较条件', 'key_points': [FACT],
        'suggested_formats': value['channels'], 'first_person': False}
    value['claims'] = [{'text': FACT, 'kind': 'fact', 'evidence_ids': ['public-source'], 'verification_status': 'verified'}]
    request = OperatorComposeRequest.model_validate(value)
    registry = OperatorRegistry()
    contexts = registry.authorize('personal_ip', request.authorized_context, request.as_of)
    canonical = content_request_payload('personal_ip', request, contexts)['canonical_block_registry']
    blocks = [{'block_ref': row['block_ref'], 'paragraph_id': 'source'} for row in canonical]
    blocks.append({'kind': 'opinion', 'text': OLD, 'evidence_ids': [], 'paragraph_id': 'judgment'})
    previous = _run('personal_ip', request, {'_model': 'synthetic', 'master_title': value['approved_proposal']['title'],
        'blocks': blocks, 'platform_variants': [{'platform': platform, 'title': platform+'审核选择', 'blocks': blocks}
            for platform in request.channels]})
    assert not previous.critic.errors
    def project(rows):
        return [{k:v for k,v in row.model_dump(mode='json').items()
            if k in {'block_id','kind','text','paragraph_id','public_text'} and v is not None} for row in rows]
    source = {'package_id':'contentpkg_personal_fixture','package_version':8,'role_id':'personal_ip',
        'master_title':previous.master_title,'master_content':previous.master_content,
        'structured_blocks':{'master':project(previous.blocks),
            'variants':{row.platform:project(row.blocks) for row in previous.platform_variants}},
        'platform_variants':[{'platform':row.platform,'title':row.title,'body':row.body} for row in previous.platform_variants],
        'native_diagnostics':{'errors':[],'quality_failure_codes':[], 'analysis_binding_reviews':[],
            'analysis_revision_candidates':[], 'runtime_critic':{'errors':[],'warnings':[]}},
        'target_surfaces':['weitoutiao'],'surface_text_sha256':{}}
    for surface,title,body in [('master',previous.master_title,previous.master_content),
            *[(row.platform,row.title,row.body) for row in previous.platform_variants]]:
        source['surface_text_sha256'][surface] = {'title_sha256':hashlib.sha256(title.encode()).hexdigest(),
            'body_sha256':hashlib.sha256(body.encode()).hexdigest()}
    value['self_review_source'] = seal(source)
    return OperatorComposeRequest.model_validate(value), contexts

@pytest.mark.parametrize('change',['wrong_role','wrong_genre','tampered_body','old_certificate'])
def test_personal_source_rejects_cross_role_and_stale_authority(change):
    request,_ = fixture(); raw=request.model_dump(mode='json')
    source=raw['self_review_source']
    if change=='wrong_role': source['role_id']='industry'; seal(source)
    elif change=='wrong_genre': raw['genre']='public_tutorial'
    elif change=='tampered_body': source['master_content']+='changed'
    else: source['structured_blocks']['master'][0]['claim_id']='old'; seal(source)
    with pytest.raises(ValidationError): OperatorComposeRequest.model_validate(raw)

def test_payload_role_cannot_be_bypassed_by_model_copy():
    request,contexts=fixture()
    with pytest.raises(ContextAuthorizationError, match='current analysis role'):
        content_request_payload('industry',request,contexts)

def test_personal_staged_round_preserves_other_surfaces_and_freshly_reviews_every_surface(monkeypatch):
    request,_=fixture(); source=deepcopy(request.self_review_source)
    monkeypatch.setattr(steps,'server_stage_route',lambda stage:{'model':'synthetic-stage'})
    calls=[]
    async def model(_system,body,_fallback,**_kwargs):
        if 'editorial_review' in body:
            calls.append('reader')
            encoded=json.dumps(body,ensure_ascii=False)
            assert 'self_review_source' not in encoded and 'native_diagnostics' not in encoded
            draft=body['editorial_review']['draft']
            assert draft['master_content']==source['master_content']
            for row in draft['platform_variants']:
                if row['platform']=='weitoutiao': assert NEW in row['body'] and OLD not in row['body']
                else: assert row['body']==next(x['body'] for x in source['platform_variants'] if x['platform']==row['platform'])
            return {'_model':'synthetic-reader',**review(body)}
        calls.append('writer')
        refs=[{'block_ref':row['block_ref']} for row in body['canonical_block_registry']]
        blocks=[*refs,{'kind':'opinion','text':NEW,'evidence_ids':[]}]
        contract=body['stage_writer_contract']
        if contract['step']=='draft_master':
            return {'_model':'synthetic-writer','master_title':'新的审核判断','blocks':blocks,'platform_variants':[]}
        return {'_model':'synthetic-writer','platform_variants':[{'platform':contract['target_surface'],
            'title':'新的审核取舍','blocks':blocks}]}
    async def run():
        registry=OperatorRegistry()
        master=await steps.run_editorial_step(registry,'personal_ip','draft_master',steps.EditorialStepRequest(compose=request),model)
        assert master['status']=='artifact',master
        assert master['artifact']['master_content']==source['master_content']
        assert not master['artifact'].get('pending_editorial_analysis')
        assert master['private_generation_receipt']['writer_candidate']['value']['master_title']=='新的审核判断'
        assert master['artifact']['server_transform']['provider_generated_preserved_text'] is False
        combined=deepcopy(master['artifact']); combined['platform_variants']=[]
        for surface in request.channels:
            result=await steps.run_editorial_step(registry,'personal_ip','adapt_platform',steps.EditorialStepRequest(
                compose=request,surface=surface,candidate=master['artifact'],candidate_signature=master['artifact_signature']),model)
            assert result['status']=='artifact',result
            combined['platform_variants'].extend(result['artifact']['platform_variants'])
        verified=await steps.run_editorial_step(registry,'personal_ip','verify_claims',steps.EditorialStepRequest(compose=request,candidate=combined),model)
        assert verified['status']=='artifact',verified
        result=await steps.run_editorial_step(registry,'personal_ip','review_editorial',steps.EditorialStepRequest(
            compose=request,candidate=verified['artifact'],candidate_signature=verified['artifact_signature']),model)
        assert result['status']=='artifact',result
        assert result['requires_human_review'] is True
        assert calls==['writer']*4+['reader']
    asyncio.run(run())
    assert request.self_review_source==source
