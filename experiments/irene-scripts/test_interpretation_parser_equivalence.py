"""Check preserved parser sources and their task-specific equivalence offline."""

import ast
import copy
import hashlib
from pathlib import Path
import types
import unittest


ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parent
V1_PATH = REPOSITORY / "provenance/unified-runs/qwen-voxtral-full-v4/answer_parsing.py"
OMNI_V1_PATH = REPOSITORY / "provenance/unified-runs/qwen25-omni-full-v4/answer_parsing.py"
V2_PATH = ROOT / "answer_parsing.py"
V1_SHA256 = "6122fe291499c6b519e0beff58f4217bd940aced976734dcb5b6d2510b2d2126"
V2_SHA256 = "3b456384baddb0b6a899568ef5350c1e6689a9a071d368864a50bc3a82d8166f"


def source_function(path, name):
    return next(node for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == name)


class InterpretationSpecializer(ast.NodeTransformer):
    """Substitute only the documented separator branch and fold string adds."""

    def visit_IfExp(self, node):
        expected = ast.parse("task == 'sarcasm'", mode="eval").body
        if ast.dump(node.test) == ast.dump(expected):
            return self.visit(node.orelse)
        return self.generic_visit(node)

    def visit_Name(self, node):
        if node.id == "separator" and isinstance(node.ctx, ast.Load):
            return ast.copy_location(ast.Constant(value=":"), node)
        return node

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "separator":
            if not isinstance(node.value, ast.Constant) or node.value.value != ":":
                raise AssertionError("Interpretation separator no longer reduces to ':'")
            return None
        return node

    def visit_BinOp(self, node):
        node = self.generic_visit(node)
        if (isinstance(node.op, ast.Add) and isinstance(node.left, ast.Constant)
                and isinstance(node.right, ast.Constant)
                and isinstance(node.left.value, str) and isinstance(node.right.value, str)):
            return ast.copy_location(ast.Constant(node.left.value + node.right.value), node)
        return node


def specialized_ast(path, name):
    node = InterpretationSpecializer().visit(copy.deepcopy(source_function(path, name)))
    return ast.dump(node, include_attributes=False)


def load_verified(path, checksum):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != checksum:
        raise AssertionError(f"Audited parser source changed: {path}")
    module = types.ModuleType(path.parent.name)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


class ParserEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v1 = load_verified(V1_PATH, V1_SHA256)
        cls.v2 = load_verified(V2_PATH, V2_SHA256)

    def test_exact_audited_sources(self):
        self.assertEqual(V1_PATH.read_bytes(), OMNI_V1_PATH.read_bytes())
        self.assertEqual(self.v1.POLICY, "strict-letter-or-exact-option-echo-v1")
        self.assertEqual(self.v2.POLICY, "strict-letter-or-exact-option-echo-v2")

    def test_specialized_source_function_bodies_are_identical(self):
        for name in ("strict_answer", "normalize_text", "parse_choice"):
            with self.subTest(function=name):
                self.assertEqual(specialized_ast(V1_PATH, name), specialized_ast(V2_PATH, name))

    def test_interpretation_behavior_matches_including_invalid_inputs(self):
        answers = [None, 7, b"A", {}, "", "A", " B\n", "a", "A.",
                   "A: meaning one", "B: meaning two", "A. meaning one",
                   "B: meaning one", "A: meaning one because reasons",
                   "A :\nmeaning\t one", "A: caf\u00e9", "A: cafe\u0301"]
        options_list = [None, [], ["one"], ["meaning one", "meaning two"],
                        ["meaning two", "meaning one"], ["same", "same"],
                        ["caf\u00e9", "other"], ["cafe\u0301", "other"],
                        [None, "other"], 7, "AB"]
        def outcome(module, answer, options):
            try:
                return ("return", module.parse_choice(answer, "interpretation", options))
            except Exception as error:
                return ("raise", type(error).__name__, str(error))
        for answer in answers:
            for options in options_list:
                with self.subTest(answer=answer, options=options):
                    self.assertEqual(outcome(self.v1, answer, options), outcome(self.v2, answer, options))

    def test_period_echo_difference_is_confined_to_historical_sarcasm(self):
        options = ["Sarcastic", "Genuine"]
        self.assertEqual(self.v1.parse_choice("A. Sarcastic", "sarcasm", options), (None, "rejected"))
        self.assertEqual(self.v2.parse_choice("A. Sarcastic", "sarcasm", options), ("A", "exact_option_echo"))
        self.assertEqual(self.v1.parse_choice("A. Sarcastic", "interpretation", options),
                         self.v2.parse_choice("A. Sarcastic", "interpretation", options))


if __name__ == "__main__":
    unittest.main()
