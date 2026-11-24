"""Remote requests must carry text on the rollout and actor replay support."""

import json
import pytest
import unittest

from api_pipeline.action_constraints import planner_constraint, REPLAY_VERSIONS
from collab_vlm.research_plan.multi_local import candidate_menu, parse_contract


def contract(request_json, *, local=False):
    data = {
        "local_observation": "roof",
        "local_evidence": ["T01"],
        "missing_information": "detail",
        "collaborator": "NONE" if local else "UAV2",
        "request": "REPLACE_ME",
        "budget": "0" if local else "1/4",
    }
    return json.dumps(data, separators=(",", ":")).replace('"REPLACE_ME"', request_json)


REMOTE_REQUEST_CASES = (
    ('"NONE "', False),
    ('" nOnE"', False),
    (r'"\rnone\t"', False),
    (r'"\u2003\u004eO\u006E\u0045\u00a0"', False),
    ('"\u3000NONE\u3000"', False),
    (r'"\u001C\u000B"', False),
    (r'"N O\u2003n\tE"', False),
    ('"n n no"', True),
    ('""', False),
    (r'"\t "', False),
    ('"N"', True),
    ('"NO"', True),
    ('"NON"', True),
    ('"no one"', True),
    ('"None of the landing pads is visible; show the roof."', True),
    (r'"\u004eone: show its boundary"', True),
    ('" 显示屋顶 "', True),
    (r'"\u4e2d\u6587"', True),
    (r'"\u00a1"', True),
    (r'" \u001a "', True),
    (r'"n\/o"', True),
)


class PlannerRequestTest(unittest.TestCase):
    def test_named_partner_requires_more_than_a_placeholder(self):
        for request, valid in (
            ("NONE/NONE", False),
            ("NONE for local-only answering.", False),
            ("NONE.", False),
            ("None or none", False),
            ("None of the roof signs is visible. Show the west entrance.", True),
            ("NONE for local-only answering. Show the far side of the roof.", True),
        ):
            with self.subTest(request=request):
                _, errors = parse_contract(
                    contract(json.dumps(request)), ("UAV2",), candidate_menu()
                )
                self.assertEqual(not errors, valid, errors)

    def test_decoded_request(self):
        for request, valid in REMOTE_REQUEST_CASES:
            with self.subTest(request=request):
                _, errors = parse_contract(contract(request), ("UAV2",), candidate_menu())
                self.assertEqual(not errors, valid, errors)
        for request, valid in [('"NONE"', True), ('"none"', False), ('"NONE "', False)]:
            _, errors = parse_contract(contract(request, local=True), ("UAV2",), candidate_menu())
            self.assertEqual(not errors, valid, errors)

    @pytest.mark.integration(packages=("xgrammar",))
    def test_generation_grammar(self):
        import xgrammar as xg

        spec = planner_constraint(("UAV2",))
        grammar = xg.Grammar.from_ebnf(spec["grammar"])
        compiler = xg.GrammarCompiler(xg.TokenizerInfo([]))
        compiled = compiler.compile_grammar(grammar)
        for request, valid in (*REMOTE_REQUEST_CASES, ('"NONE"', False)):
            with self.subTest(request=request):
                matcher = xg.GrammarMatcher(compiled, terminate_without_stop_token=True)
                self.assertEqual(
                    matcher.accept_string(contract(request)) and matcher.is_terminated(), valid
                )
        matcher = xg.GrammarMatcher(compiled, terminate_without_stop_token=True)
        self.assertTrue(
            matcher.accept_string(contract('"NONE"', local=True)) and matcher.is_terminated()
        )
        self.assertIn("tiles_v5_xgrammar_v5_prefix_tree_shared_tagged_answer", REPLAY_VERSIONS)
