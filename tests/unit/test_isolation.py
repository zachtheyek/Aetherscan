"""
The per-test isolation of logging levels (#595).

What a test captures with `caplog` must not depend on which tests ran before it. Two
things see to that: pytest's `log_level` (pyproject.toml) lowers the root logger to the
configured level for each test and restores it afterwards, and a wrapper around each test
in tests/conftest.py restores the levels of the named loggers.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
from pathlib import Path

# Created at import, so both exist before either test of the pair below runs.
_KEPT = logging.getLogger("aetherscan.tests.isolation.kept")
_KEPT.setLevel(logging.WARNING)
_UNSET = logging.getLogger("aetherscan.tests.isolation.unset")

# What the first test of the pair was given, for the second to compare with.
_given: dict[str, int] = {}


def _conftest():
    """tests/conftest.py as a module (the repository root is not importable under bare pytest)."""
    path = Path(__file__).resolve().parents[1] / "conftest.py"
    spec = importlib.util.spec_from_file_location("aetherscan_tests_conftest_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_restore_puts_recorded_levels_back_and_leaves_new_loggers():
    conftest = _conftest()
    known = logging.getLogger("aetherscan.tests.isolation.known")
    known.setLevel(logging.WARNING)
    try:
        levels = conftest._snapshot_logger_levels()
        assert levels["aetherscan.tests.isolation.known"] == logging.WARNING
        # The loggers the pipeline's logger configures exist from the first snapshot on.
        assert set(conftest._PIPELINE_SET_LOGGERS) <= set(levels)

        known.setLevel(logging.DEBUG)
        created = logging.getLogger("aetherscan.tests.isolation.created_later")
        created.setLevel(logging.ERROR)
        conftest._restore_logger_levels(levels)

        assert known.level == logging.WARNING
        assert created.level == logging.ERROR
    finally:
        known.setLevel(logging.NOTSET)
        logging.getLogger("aetherscan.tests.isolation.created_later").setLevel(logging.NOTSET)


def test_the_configured_level_is_info(request):
    assert request.config.getini("log_level") == "INFO"
    if not request.config.getoption("log_level"):
        # pytest lowers the root to the configured level (it keeps a lower one, such as
        # --log-cli-level=DEBUG gives): INFO records are captured in every test.
        assert logging.getLogger().isEnabledFor(logging.INFO)


def test_a_test_may_change_levels():
    """Leaves levels changed on purpose; the next test checks that they did not leak."""
    root = logging.getLogger()
    _given["root"] = root.level
    _given["py.warnings"] = logging.getLogger("py.warnings").level
    # BELOW the level this test was given: pytest would lower a leaked higher level again by
    # itself, and the check in the next test would pass whether or not anything was restored.
    # Under --log-level=NOTSET (or 1) nothing is lower, and the root is not checked.
    if root.level > 1:
        root.setLevel(root.level - 1)
    _KEPT.setLevel(logging.DEBUG)
    _UNSET.setLevel(logging.CRITICAL)
    logging.getLogger("py.warnings").setLevel(logging.ERROR)


def test_the_next_test_does_not_see_them():
    # Passes on its own as well: without the test above there is nothing to compare with,
    # and the named loggers hold the levels set at import.
    root = logging.getLogger().level
    assert root == _given.get("root", root)
    assert _KEPT.level == logging.WARNING
    assert _UNSET.level == logging.NOTSET
    warnings_level = logging.getLogger("py.warnings").level
    assert warnings_level == _given.get("py.warnings", warnings_level)


_ROOT = "<root>"
_COMPUTED = "<computed>"


def _scope_nodes(scope: ast.AST):
    """The nodes of one scope (a module or a function), without the functions nested in it."""
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))


def _logger_of(call: ast.Call) -> str | None:
    """Which logger a call returns: a name, the root, "computed", or None if it is no logger."""
    if not isinstance(call.func, ast.Attribute):
        return None
    if call.func.attr == "get_logger":
        # The package has a get_logger() of its own (the pipeline's logger object), so
        # only TensorFlow's is read as the `tensorflow` logger; any other is reported.
        return "tensorflow" if ast.unparse(call.func.value) in {"tf", "tensorflow"} else _COMPUTED
    if call.func.attr != "getLogger":
        return None
    arguments = list(call.args) + [keyword.value for keyword in call.keywords]
    if not arguments:
        return _ROOT
    first = arguments[0]
    if isinstance(first, ast.Constant) and isinstance(first.value, str):
        return first.value or _ROOT
    if isinstance(first, ast.Constant) and first.value is None:
        return _ROOT
    return _COMPUTED


def _loggers_given_a_level(source: str) -> tuple[set[str], list[str]]:
    """The named loggers a module calls `setLevel` on, and the calls that could not be read.

    Scope by scope (the module's top level and each function on its own). A logger is known by
    the variable it was assigned to in that scope: from `logging.getLogger(...)` with a literal
    name (positional or `name=`), from `logging.getLogger()` (the root: pytest's job, not
    counted) or from `tf.get_logger()` (the `tensorflow` logger). A variable bound to two
    different loggers in one scope, a computed name, a `get_logger()` that is not
    TensorFlow's, a `setLevel` inside a lambda, and a receiver that is neither a known logger
    nor named like a handler are reported. Not seen, by design: a level set by assigning to `.level`, through a
    bound `setLevel` passed elsewhere, through a helper that takes the logger as an
    argument or through `logging.config`; revisit this reader if the package starts doing
    any of that.
    """
    tree = ast.parse(source)
    # A lambda is a scope too. It cannot bind a name, so a `setLevel` in one is reported.
    scopes: list[ast.AST] = [tree] + [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
    ]
    named: set[str] = set()
    unread: list[str] = []
    for scope in scopes:
        nodes = list(_scope_nodes(scope))
        bound: dict[str, set[str]] = {}
        for node in nodes:
            if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
                continue
            which = _logger_of(node.value)
            if which is None:
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    bound.setdefault(target.id, set()).add(which)
        for node in nodes:
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            if node.func.attr != "setLevel":
                continue
            receiver = node.func.value
            text = ast.unparse(receiver)
            where = f"line {node.lineno}: {text}.setLevel"
            if isinstance(receiver, ast.Name) and receiver.id in bound:
                loggers = bound[receiver.id]
                if len(loggers) > 1:
                    unread.append(f"{where}: bound to more than one logger in its scope")
                elif _COMPUTED in loggers:
                    unread.append(f"{where}: on a logger whose name is computed")
                elif _ROOT not in loggers:
                    named.update(loggers)
            elif isinstance(receiver, ast.Call) and _logger_of(receiver) is not None:
                which = _logger_of(receiver)
                if which == _COMPUTED:
                    unread.append(f"{where}: on a logger whose name is computed")
                elif which != _ROOT:
                    named.add(which)
            elif not text.endswith("handler"):
                unread.append(where)
    return named, unread


def test_the_wrapper_knows_every_logger_the_pipeline_gives_a_level():
    """The wrapper pre-creates the loggers that the pipeline gives a level. If any module of the
    package starts setting a level on another named logger, that logger must join the list in
    tests/conftest.py, or its level leaks from the first test that runs that code. Read from
    the source of the whole package, so that the check does not depend on which loggers exist
    or on their levels, and starts nothing."""
    package = Path(__file__).resolve().parents[2] / "src" / "aetherscan"
    named: set[str] = set()
    unread: list[str] = []
    for source in sorted(package.rglob("*.py")):
        module_named, module_unread = _loggers_given_a_level(source.read_text(encoding="utf-8"))
        named |= module_named
        unread += [f"{source.relative_to(package)}: {line}" for line in module_unread]
    assert not unread, unread
    assert named == set(_conftest()._PIPELINE_SET_LOGGERS)


def test_the_reader_of_the_logger_module_sees_what_it_should():
    named, unread = _loggers_given_a_level(
        "import logging\n"
        "import tensorflow as tf\n"
        "root = logging.getLogger()\n"
        "root.setLevel(10)\n"
        "a = logging.getLogger('one')\n"
        "a.setLevel(20)\n"
        "b = tf.get_logger()\n"
        "b.setLevel(20)\n"
        "file_handler = logging.StreamHandler()\n"
        "file_handler.setLevel(30)\n"
        "c = logging.getLogger(name)\n"
        "c.setLevel(40)\n"
        "logging.getLogger('direct').setLevel(50)\n"
        "rollback.callback(a.setLevel, a.level)\n"
        "by_keyword = logging.getLogger(name='keyword')\n"
        "by_keyword.setLevel(10)\n"
        "third_handler = logging.getLogger('named_like_a_handler')\n"
        "third_handler.setLevel(10)\n"
        "def first():\n"
        "    shared = logging.getLogger()\n"
        "    shared.setLevel(10)\n"
        "def second():\n"
        "    shared = logging.getLogger('shadowed')\n"
        "    shared.setLevel(10)\n"
        "def third():\n"
        "    twice = logging.getLogger('x')\n"
        "    twice = logging.getLogger('y')\n"
        "    twice.setLevel(10)\n"
        "    unknown.setLevel(10)\n"
        "def fourth():\n"
        "    own = pipeline.get_logger()\n"
        "    own.setLevel(10)\n"
        "def fifth():\n"
        "    late = logging.getLogger('in_a_lambda')\n"
        "    rollback.callback(lambda: late.setLevel(10))\n"
    )
    assert named == {
        "one",
        "tensorflow",
        "direct",
        "keyword",
        "named_like_a_handler",
        "shadowed",
    }
    assert len(unread) == 5, unread
    assert any(line.endswith("late.setLevel") for line in unread)
    assert any("computed" in line and "c.setLevel" in line for line in unread)
    assert any("computed" in line and "own.setLevel" in line for line in unread)
    assert any("more than one logger" in line and "twice.setLevel" in line for line in unread)
    assert any(line.endswith("unknown.setLevel") for line in unread)
