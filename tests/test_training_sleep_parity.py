import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from training_sleep_eval import score_answers, make_fixture, fixture_items, retention_gate
from training_sleep_parity import compare_export


class ParityTests(unittest.TestCase):
    def reports(self, items, left, right):
        reports = []
        for answers, backend in ((left, 'hf'), (right, 'ollama_http')):
            report = score_answers(items, answers)
            report.update(answers=answers, model_digest=backend, identity={'backend': backend},
                execution={'context':'single_user_message_without_sources', 'settings':{
                    'max_tokens':128,'context_length':1024,'seed':0,'temperature':0,'think':False,
                    'prompt_policy':'budget_guidance_v1','truncation_policy':'record_failure'}})
            reports.append(report)
        return reports

    def test_equal_aggregate_scores_do_not_hide_swapped_answers(self):
        items = [{'id':'a','group':'batch-1','answer':'blue'}, {'id':'b','group':'batch-1','answer':'green'}]
        left, right = self.reports(items, {'a':'blue','b':'wrong'}, {'a':'wrong','b':'green'})
        self.assertEqual(left['groups'], right['groups'])
        result = compare_export(items,left,right)
        self.assertEqual(result['groups']['batch-1']['regressions'],1)
        self.assertEqual(result['groups']['batch-1']['improvements'],1)
        self.assertNotIn('passed',result)
        with self.assertRaises((ValueError,KeyError)):
            retention_gate(result,result,result,new_group='batch-1')

    def test_protocol_is_strict_and_facts_use_scorer_normalization(self):
        items = [{'id':'a','group':'batch-1','answer':'Blue'}, {'id':'b','group':'protocol','answer':'{"ok":true}'}]
        reports = self.reports(items, {'a':'blue.','b':'{"ok":true}'}, {'a':' BLUE ','b':'{ "ok":true }'})
        result = compare_export(items,*reports)
        self.assertEqual(result['groups']['batch-1']['same_answer'],1)
        self.assertEqual(result['changes'][0]['kind'],'regression')

    def test_invalid_settings_scores_and_backends_are_rejected(self):
        items = [{'id':'a','group':'general','answer':'7'}]
        left,right=self.reports(items,{'a':'7'},{'a':'7'})
        for change in (lambda x:x['execution']['settings'].update(prompt_policy='other'),
                       lambda x:x['groups']['general'].update(correct=0),
                       lambda x:x.update(fixture_hash='other'),
                       lambda x:x['identity'].update(backend='hf')):
            altered=copy.deepcopy(right);change(altered)
            with self.assertRaises(ValueError): compare_export(items,left,altered)

    def test_generation_failures_are_visible_and_validated(self):
        items=[{'id':'a','group':'general','answer':'7'}]
        left,right=self.reports(items,{'a':'7'},{'a':''})
        right['probe_failures']={'a':{'kind':'generation_limit','response':'7'}}
        result=compare_export(items,left,right)
        self.assertEqual(result['groups']['general']['exported_failures'],1)
        self.assertEqual(result['changes'][0]['kind'],'regression')
        right['probe_failures']['unknown']=right['probe_failures']['a']
        with self.assertRaises(ValueError):compare_export(items,left,right)

    def test_cli_outputs_diagnostic_without_writing_assessment(self):
        fixture=make_fixture();items=fixture_items(fixture,1)
        answers={i['id']:i['answer'] for i in items}
        reports=self.reports(items,answers,answers)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name,value in zip(('fixture','candidate','exported'),(fixture,*reports)):
                (root/(name+'.json')).write_text(json.dumps(value))
            command=[sys.executable,'scripts/training/sleep_lab.py','compare-export','--cycle','1']
            for name in ('fixture','candidate','exported'):command += ['--'+name,str(root/(name+'.json'))]
            result=json.loads(subprocess.check_output(command))
            self.assertEqual(result['changes'],[])
            self.assertEqual(len(list(root.iterdir())),3)
