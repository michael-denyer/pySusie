"""``_core.pyi`` against the compiled module."""

import inspect

from pysusie import _core


def test_require_lambda_has_a_signature():
    # A parameter named after the keyword lambda gave a text signature inspect cannot parse.
    assert list(inspect.signature(_core.require_lambda).parameters) == ["lambda_"]
