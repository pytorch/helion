"""The proposals of a search over a long list-valued field.

``ListOf.pattern_neighbors`` and ``ListOf.encode``
(helion/autotuner/config_fragment.py) are held to the two functions as they
were at 6972d8c3b, which are kept below as the specification, and the
tree-guided generator of the LFBO searches
(``LFBOTreeSearch._generate_neighbors``,
helion/autotuner/surrogate_pattern_search.py) to the path it took there for
every proposal: the same neighbors, encodings and proposals in the same order,
from the same random draws.  Counts of the elements encoded and of the value
keys the generator takes pin what the encoder and the generator save: the
encoder kept below encodes every element of a list, and the generator took the
keys of two whole configs for every candidate.
"""

from __future__ import annotations

import contextlib
from decimal import Decimal
import functools
import random
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from helion.autotuner import surrogate_pattern_search
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_fragment import ConfigSpecFragment
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_fragment import IntegerFragment
from helion.autotuner.config_fragment import ListOf
from helion.autotuner.config_fragment import ListOfChoices
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.autotuner.config_fragment import _same_search_value
from helion.autotuner.surrogate_pattern_search import LFBOPatternSearch
from helion.autotuner.surrogate_pattern_search import LFBOTreeSearch
from helion.runtime.config import _config_value_key

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Hashable
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only


def _pattern_neighbors_at_6972d8c3b(
    self: ListOf, current: object, radius: int = 1
) -> list[object]:
    """``ListOf.pattern_neighbors`` as it was."""
    if not isinstance(current, list) or len(current) != self.length:
        raise ValueError(f"Expected list of length {self.length}, got {current!r}")

    neighbors: list[object] = []
    # For each position, try all neighbors from the inner fragment
    for i in range(self.length):
        for neighbor_value in self.inner.pattern_neighbors(current[i], radius):
            neighbor = current.copy()
            neighbor[i] = neighbor_value
            neighbors.append(neighbor)
    if self.length > 1:
        values: list[object] = []
        for value in [
            self.inner.default(),
            *self.inner.pattern_neighbors(self.inner.default(), radius),
        ]:
            if not any(_same_search_value(value, prior) for prior in values):
                values.append(value)
        for value in values:
            uniform = [value] * self.length
            if not _same_search_value(uniform, current) and not any(
                _same_search_value(uniform, prior) for prior in neighbors
            ):
                neighbors.append(uniform)
    return neighbors


def _encode_at_6972d8c3b(self: ListOf, value: object) -> list[float]:
    """``ListOf.encode`` as it was."""
    assert isinstance(value, list)
    encoded = []
    for v in value:
        encoded.extend(self.inner.encode(v))
    return encoded


# The eviction policies of a load, and as many loads as the kernel that showed
# the cost has: its search spent most of its time proposing.
_POLICIES = (
    "",
    "first",
    "last",
    "streaming",
    "l2_last",
    "l1_l2_first",
    "l1_l2_last",
    "nc_l2_first",
)
_SITES = 93
_POLICY_LIST = ListOf(EnumFragment(_POLICIES), _SITES)


class _Tagged(list):
    """A list of a type of its own: its value key holds its identity."""


def _list_cases() -> list[tuple[ListOf, int, list[object]]]:
    """(fragment, radius, current list): random lists, and the lists a uniform
    proposal repeats (the uniform list itself, and the lists one element away
    from it), beside lists two elements away, which it does not."""
    rng = random.Random(0)
    cases: list[tuple[ListOf, int, list[object]]] = [
        (_POLICY_LIST, 1, [rng.choice(_POLICIES) for _ in range(_SITES)])
        for _ in range(3)
    ]
    for value in ("", "last"):
        uniform: list[object] = [value] * _SITES
        one_away = [*uniform]
        one_away[17] = "first"
        two_away = [*one_away]
        two_away[40] = "streaming"
        cases += [(_POLICY_LIST, 1, lists) for lists in (uniform, one_away, two_away)]
    # values that compare equal and are not the same choice
    signs = ListOf(EnumFragment((0.0, -0.0, 1.0)), 4)
    cases += [
        (signs, 1, [0.0, 0.0, 0.0, 0.0]),
        (signs, 1, [-0.0, -0.0, -0.0, -0.0]),
        (signs, 1, [0.0, -0.0, 0.0, 0.0]),
        (signs, 1, [1.0, 0.0, -0.0, 0.0]),
    ]
    integers = ListOf(IntegerFragment(1, 8, 3), 5)
    cases += [
        (integers, radius, lists)
        for radius in (1, 2)
        for lists in (
            [3, 3, 3, 3, 3],
            [3, 3, 4, 3, 3],
            [1, 8, 3, 3, 3],
            [3, 5, 3, 3, 3],
        )
    ]
    powers = ListOf(PowerOfTwoFragment(1, 64, 8), 3)
    cases += [
        (powers, radius, lists)
        for radius in (1, 2)
        for lists in ([8, 8, 8], [8, 16, 8], [8, 48, 8], [64, 1, 2])
    ]
    booleans = ListOf(BooleanFragment(), 3)
    cases += [(booleans, 1, lists) for lists in ([True] * 3, [True, False, True])]
    nested = ListOf(ListOf(EnumFragment(("a", "b")), 2), 3)
    cases += [
        (nested, 1, [["a", "a"], ["a", "a"], ["a", "a"]]),
        (nested, 1, [["a", "a"], ["a", "b"], ["a", "a"]]),
        (nested, 1, [["b", "a"], ["a", "b"], ["a", "a"]]),
    ]
    # no uniform proposals for one element
    cases.append((ListOf(EnumFragment(("a", "b", "c")), 1), 1, ["a"]))
    letters = ListOf(EnumFragment(("a", "b", "c")), 3)
    cases += [
        (letters, 1, _Tagged(["a", "a", "a"])),
        (letters, 1, _Tagged(["a", "b", "a"])),
        (letters, 1, _Tagged(["c", "b", "a"])),
    ]
    return cases


def _keys(values: list[Any]) -> list[Hashable]:
    """Values by identity as the search sees it: 0.0 is not -0.0, 1 is not True."""
    return [_config_value_key(value) for value in values]


@pytest.mark.parametrize("case", range(len(_list_cases())))
def test_a_lists_neighbors_and_encoding_are_the_ones_it_had(case: int) -> None:
    fragment, radius, current = _list_cases()[case]
    neighbors = fragment.pattern_neighbors(current, radius)
    with _as_it_was():
        expected = fragment.pattern_neighbors(current, radius)
        # the current list, some one-element neighbors and the uniform lists
        encoded = [current, *expected[:4], *expected[-len(_POLICIES) :]]
        expected_encodings = [fragment.encode(value) for value in encoded]
    assert _keys(neighbors) == _keys(expected)
    assert all(type(neighbor) is list for neighbor in neighbors)
    assert [fragment.encode(value) for value in encoded] == expected_encodings


def test_a_uniform_list_is_proposed_once() -> None:
    # One load away from every policy list being "last": the uniform "last"
    # list is the one-element neighbor of that load, and comes once.
    current: list[object] = ["last"] * _SITES
    current[17] = "first"
    neighbors = _POLICY_LIST.pattern_neighbors(current)
    assert _keys(neighbors).count(_config_value_key(["last"] * _SITES)) == 1
    assert len(neighbors) == _SITES * (len(_POLICIES) - 1) + len(_POLICIES) - 1
    # ... and the current list is not proposed at all
    uniform: list[object] = ["last"] * _SITES
    neighbors = _POLICY_LIST.pattern_neighbors(uniform)
    assert _config_value_key(uniform) not in _keys(neighbors)
    assert len(neighbors) == _SITES * (len(_POLICIES) - 1) + len(_POLICIES) - 1


def test_a_list_of_choices_keeps_each_position_in_its_own() -> None:
    """``ListOfChoices`` (``cross_loop_transport``): a position defaults to,
    proposes, draws and mutates only its own choices, a uniform list is one of
    a value every position takes, and each position encodes over the inner
    enum's choices."""
    field = ListOfChoices(
        EnumFragment(choices=("a", "b", "c")),
        length=3,
        choices=(("a", "b", "c"), ("a", "c"), ("a", "c")),
    )
    assert field.default() == ["a", "a", "a"]
    assert field.cardinality() == 12
    assert field.pattern_neighbors(["a", "a", "a"]) == [
        ["b", "a", "a"],
        ["c", "a", "a"],
        ["a", "c", "a"],
        ["a", "a", "c"],
        ["c", "c", "c"],
    ]
    assert field.encode(["b", "c", "a"]) == [0, 1, 0, 0, 0, 1, 1, 0, 0]
    rng = random.getstate()
    try:
        random.seed(0)
        for _ in range(64):
            value = field.random()
            mutated = field.differential_mutation(value, field.random(), field.random())
            for drawn in (value, mutated):
                assert all(v in c for v, c in zip(drawn, field.choices, strict=True))
    finally:
        random.setstate(rng)


def test_a_list_encodes_each_distinct_value_once() -> None:
    rng = random.Random(2)
    current = [rng.choice(_POLICIES) for _ in range(_SITES)]
    encode = EnumFragment.encode
    encoded: list[object] = []

    def counted(self: EnumFragment, value: object) -> list[float]:
        encoded.append(value)
        return encode(self, value)

    with patch.object(EnumFragment, "encode", counted):
        result = _POLICY_LIST.encode(current)
    assert sorted(map(str, encoded)) == sorted(set(map(str, current)))
    assert result == _encode_at_6972d8c3b(_POLICY_LIST, current)
    # equal values that are not the same choice are encoded apart
    signs = ListOf(EnumFragment((0.0, -0.0, 1.0)), 4)
    assert signs.encode([0.0, -0.0, 0.0, 1.0]) == [
        *(1.0, 0.0, 0.0),
        *(0.0, 1.0, 0.0),
        *(1.0, 0.0, 0.0),
        *(0.0, 0.0, 1.0),
    ]
    # Elements that are lists themselves are no dict keys the plain way: they
    # are told apart by their value keys, and a list that comes twice is
    # encoded once ("a" and "b" for the first, "b" for the last).
    nested = ListOf(ListOf(EnumFragment(("a", "b")), 2), 3)
    encoded.clear()
    with patch.object(EnumFragment, "encode", counted):
        result = nested.encode([["a", "b"], ["a", "b"], ["b", "b"]])
    assert encoded == ["a", "b", "b"]
    assert result == [
        *(1.0, 0.0, 0.0, 1.0),
        *(1.0, 0.0, 0.0, 1.0),
        *(0.0, 1.0, 0.0, 1.0),
    ]


def test_a_list_keeps_a_copy_of_an_encoding() -> None:
    # The encoder hands out one list for every answer here: what the list
    # fragment keeps of the first "a" is not written again by the "b".
    answer: list[float] = []
    encode = EnumFragment.encode

    def one_list(self: EnumFragment, value: object) -> list[float]:
        answer[:] = encode(self, value)
        return answer

    letters = ListOf(EnumFragment(("a", "b")), 3)
    with patch.object(EnumFragment, "encode", one_list):
        result = letters.encode(["a", "b", "a"])
    assert result == [*(1.0, 0.0), *(0.0, 1.0), *(1.0, 0.0)]


class _OneList(ConfigSpecFragment):
    """A fragment from outside the module: an integer from 0 to 3 whose
    neighbors, and whose encoding, come in one list that the next call writes
    again."""

    def __init__(self) -> None:
        self.neighbors: list[object] = []
        self.encoding: list[float] = []

    def default(self) -> object:
        return 0

    def pattern_neighbors(self, current: object, radius: int = 1) -> list[object]:
        assert isinstance(current, int)
        self.neighbors[:] = [
            value for value in range(4) if 0 < abs(value - current) <= radius
        ]
        return self.neighbors

    def encode(self, value: object) -> list[float]:
        assert isinstance(value, int)
        self.encoding[:] = [float(value)]
        return self.encoding


class _ByPlaces(ConfigSpecFragment):
    """A fragment from outside the module whose encoding reads a number's
    decimal places, which its value key does not hold: ``Decimal("1.0")``
    equals ``Decimal("1.00")``."""

    def default(self) -> object:
        return Decimal("0.0")

    def pattern_neighbors(self, current: object, radius: int = 1) -> list[object]:
        assert isinstance(current, Decimal)
        return [Decimal(number) for number in range(3) if number != current]

    def encode(self, value: object) -> list[float]:
        assert isinstance(value, Decimal)
        return [float(len(str(value).partition(".")[2]))]


class _Counting(IntegerFragment):
    """A fragment of the module's own kind whose subclass encodes a value by
    the calls so far as well."""

    calls = 0

    def encode(self, value: object) -> list[float]:
        self.calls += 1
        return [*super().encode(value), float(self.calls)]


def _with_an_encode_of_its_own(fragment: ConfigSpecFragment) -> ConfigSpecFragment:
    """``fragment``, a fragment of the module's own class, with an ``encode``
    set on the instance: it encodes a value by the calls so far as well."""
    encode = fragment.encode
    calls: list[object] = []

    def counted(value: object) -> list[float]:
        calls.append(value)
        return [*encode(value), float(len(calls))]

    fragment.encode = counted  # type: ignore[method-assign]
    return fragment


class _ByTag(list):
    """A list that compares and hashes by a tag of its own: two of one tag
    have one value key, whatever they hold."""

    def __init__(self, tag: str, items: list[object]) -> None:
        super().__init__(items)
        self.tag = tag

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ByTag) and self.tag == other.tag

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(self.tag)


def _claims_to_be(claims: type) -> type:
    """The class of a class that compares equal to ``claims`` and hashes as
    it does: a membership test of exact types (``type(x) in (int, str)``)
    takes its instances for instances of that class.  A class made with it
    is defined inside the test that uses it and is freed after that test.
    One that stayed for the process could be taken for ``claims`` by a
    later test wherever classes are looked up by equality: the caches of
    abstract base classes hold weak references, which compare by what they
    refer to."""

    class _ClaimsToBe(type):
        def __eq__(cls, other: object) -> bool:
            return other is claims or super().__eq__(other)

        def __hash__(cls) -> int:
            return hash(claims)

    return _ClaimsToBe


def _a_list_of_a_fragment_taken_for_integer() -> ListOf:
    """A list of a fragment from outside the module whose class compares
    equal to the module's ``IntegerFragment`` and holds none of its fields."""

    class _TakenForInteger(
        ConfigSpecFragment, metaclass=_claims_to_be(IntegerFragment)
    ):
        def default(self) -> object:
            return 0

        def pattern_neighbors(self, current: object, radius: int = 1) -> list[object]:
            assert isinstance(current, int)
            return [value for value in range(3) if value != current]

        def encode(self, value: object) -> list[float]:
            assert isinstance(value, int)
            return [float(value), 7.0]

    return ListOf(_TakenForInteger(), 3)


# A fragment that this module does not define is asked what it was asked at
# 6972d8c3b, for every element: nothing about its answers is taken for granted.
# The same holds for an instance of the module's own class that carries an
# ``encode`` of its own, and for an element whose key is coarser than what it
# holds.  9 cases on one axis, the inner fragment with its lists: each id
# names what that fragment or its elements do that a value key does not hold.
@pytest.mark.parametrize(
    ("fragment", "lists"),
    [
        pytest.param(
            lambda: ListOf(_OneList(), 3),
            # ([0, 0, 0] is the first element's neighbor of [1, 0, 0])
            [[1, 0, 0], [0, 0, 0], [3, 1, 2], [1, 2, 1]],
            id="one-list-for-every-answer",
        ),
        pytest.param(
            lambda: ListOf(_ByPlaces(), 3),
            [
                [Decimal("1.0"), Decimal("1.00"), Decimal("1.0")],
                [Decimal("2.000"), Decimal("0.0"), Decimal(0)],
            ],
            id="an-encoding-finer-than-the-key",
        ),
        pytest.param(
            lambda: ListOf(ListOf(_ByPlaces(), 2), 2),
            [
                [[Decimal("1.0"), Decimal("1.0")], [Decimal("1.00"), Decimal("1.00")]],
                [[Decimal("2.000"), Decimal("0.0")], [Decimal(2), Decimal("0.0")]],
            ],
            id="a-list-of-such-a-fragment",
        ),
        pytest.param(
            lambda: ListOf(_Counting(1, 8, 3), 4),
            [[3, 3, 3, 3], [3, 5, 3, 5]],
            id="a-subclass-that-counts-its-calls",
        ),
        pytest.param(
            # (plain rows that come twice: the inner list asks its fragment
            # for every element of each, whatever the outer list keeps)
            lambda: ListOf(ListOf(_Counting(1, 8, 3), 2), 2),
            [[[3, 3], [3, 3]], [[3, 5], [3, 5]]],
            id="a-list-of-lists-of-that-subclass",
        ),
        pytest.param(
            lambda: ListOf(_with_an_encode_of_its_own(IntegerFragment(1, 8, 3)), 4),
            [[3, 3, 3, 3], [3, 5, 3, 5]],
            id="an-instance-with-an-encode-of-its-own",
        ),
        pytest.param(
            lambda: ListOf(_with_an_encode_of_its_own(ListOf(BooleanFragment(), 1)), 2),
            [[[True], [True]], [[False], [True]]],
            id="a-list-instance-with-an-encode-of-its-own",
        ),
        pytest.param(
            lambda: ListOf(ListOf(BooleanFragment(), 1), 2),
            [
                [_ByTag("x", [False]), _ByTag("x", [True])],
                [_ByTag("x", [True]), _ByTag("y", [True])],
            ],
            id="elements-of-one-key-that-hold-two-values",
        ),
        pytest.param(
            _a_list_of_a_fragment_taken_for_integer,
            [[1, 0, 0], [2, 2, 1]],
            id="a-class-that-compares-equal-to-one-of-the-module",
        ),
    ],
)
def test_a_fragment_from_elsewhere_is_asked_what_it_was_asked(
    fragment: Callable[[], ListOf], lists: list[list[object]]
) -> None:
    for current in lists:
        for radius in (1, 2):
            neighbors = fragment().pattern_neighbors(current, radius)
            # (both list functions as they were, at every level of a list)
            with _as_it_was():
                expected = fragment().pattern_neighbors(current, radius)
            assert _keys(neighbors) == _keys(expected)
        encoding = fragment().encode(current)
        with _as_it_was():
            expected_encoding = fragment().encode(current)
        assert encoding == expected_encoding


def test_two_elements_of_one_key_are_encoded_by_what_they_hold() -> None:
    # Two lists of a type that compares by its tag are one value to the
    # search and hold two values: each is encoded where it stands.
    fragment = ListOf(ListOf(BooleanFragment(), 1), 2)
    rows: list[object] = [_ByTag("x", [False]), _ByTag("x", [True])]
    assert _config_value_key(rows[0]) == _config_value_key(rows[1])
    assert fragment.encode(rows) == [0.0, 1.0]
    # ... and so is a plain list that holds such a list.
    deeper = ListOf(ListOf(ListOf(BooleanFragment(), 1), 1), 2)
    assert _config_value_key([rows[0]]) == _config_value_key([rows[1]])
    assert deeper.encode([[rows[0]], [rows[1]]]) == [0.0, 1.0]

    # ... and so are two ints of a class that compares equal to ``int`` (the
    # exact types are compared by identity) and that compare and hash by a
    # tag of their own: one key, two numbers.
    class _TaggedInt(int, metaclass=_claims_to_be(int)):
        tag = ""

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _TaggedInt) and self.tag == other.tag

        def __hash__(self) -> int:
            return hash(self.tag)

    def tagged(tag: str, number: int) -> _TaggedInt:
        value = _TaggedInt(number)
        value.tag = tag
        return value

    numbers: list[object] = [tagged("x", 3), tagged("x", 5)]
    assert _TaggedInt in (bool, int)
    assert _config_value_key(numbers[0]) == _config_value_key(numbers[1])
    assert ListOf(IntegerFragment(1, 8, 3), 2).encode(numbers) == [3.0, 5.0]

    # ... and so are two ints of a class that compares equal to ``list``:
    # the encoder does not walk them, whatever a key would make of them.
    class _IntTakenForList(int, metaclass=_claims_to_be(list)):
        def __iter__(self) -> Iterator[object]:
            raise AssertionError("an int was walked as a list")

    walked: list[object] = [_IntTakenForList(3), _IntTakenForList(5)]
    assert _IntTakenForList in (list, tuple)
    assert ListOf(IntegerFragment(1, 8, 3), 2).encode(walked) == [3.0, 5.0]


# A search space with the long list among scalar fields, as a kernel's is:
# two block sizes, the warps, the policies, and three more fields.
_FIELDS: list[ConfigSpecFragment] = [
    PowerOfTwoFragment(16, 128, 32),
    PowerOfTwoFragment(16, 128, 64),
    PowerOfTwoFragment(2, 16, 4),
    _POLICY_LIST,
    EnumFragment(("a", "b", "c")),
    BooleanFragment(),
    ListOf(EnumFragment((0.0, -0.0, 1.0)), 4),
]


def _encode_config(flat: list[object]) -> list[float]:
    return [
        part
        for field, value in zip(_FIELDS, flat, strict=True)
        for part in field.encode(value)
    ]


def _random_flat(rng: random.Random) -> list[object]:
    return [
        rng.choice((16, 32, 64, 128)),
        rng.choice((16, 32, 64, 128)),
        rng.choice((2, 4, 8, 16)),
        [rng.choice(_POLICIES) for _ in range(_SITES)],
        rng.choice(("a", "b", "c")),
        rng.choice((True, False)),
        [rng.choice((0.0, -0.0, 1.0)) for _ in range(4)],
    ]


def _project(
    base: list[object], requested: list[object], **kwargs: object
) -> list[object]:
    """A backend's conditional update of a proposal, in its three outcomes: a
    changed copy, an equal copy, and the request itself."""
    if requested[4] == "b" and requested[5] is True:
        return [*requested[:5], False, *requested[6:]]
    if requested[4] == "c":
        return [*requested]
    return requested


@functools.cache
def _forest() -> RandomForestClassifier:
    rng = random.Random(3)
    samples = [_random_flat(rng) for _ in range(60)]
    labels = [rng.randrange(2) for _ in samples]
    forest = RandomForestClassifier(n_estimators=8, max_depth=8, random_state=0)
    forest.fit(np.array([_encode_config(flat) for flat in samples]), labels)
    return forest


def _search(
    kind: type[LFBOPatternSearch],
    generation: int,
    project: Callable[..., list[object]],
) -> LFBOPatternSearch:
    search = kind.__new__(kind)
    search.num_neighbors = 3
    search.num_neighbors_cap = -1
    search.radius = 2
    search.surrogate = _forest()
    # (the proposals of generation N are drawn before the search counts it)
    search._autotune_metrics = SimpleNamespace(num_generations=generation - 1)
    search._encoded_to_flat_mapping = None
    search.config_gen = SimpleNamespace(
        flat_spec=_FIELDS,
        block_size_indices=[0, 1],
        num_warps_index=2,
        overridden_flat_indices=set(),
        conditional_neighbor=project,
        encode_config=_encode_config,
        config_spec=SimpleNamespace(tensor_numel_constraints=[]),
    )
    return search


@contextlib.contextmanager
def _as_it_was() -> Iterator[None]:
    """The two list functions as they were at 6972d8c3b, for every list
    fragment, a list's inner one included."""
    with (
        patch.object(ListOf, "pattern_neighbors", _pattern_neighbors_at_6972d8c3b),
        patch.object(ListOf, "encode", _encode_at_6972d8c3b),
    ):
        yield


def _copied(project: Callable[..., list[object]]) -> Callable[..., list[object]]:
    """``project`` handing back a copy of what it returns.  The copy is never
    the request itself, so the tree-guided generator takes the keys of the
    two configs for every proposal, which is what it did at 6972d8c3b."""
    return lambda base, requested, **kwargs: [*project(base, requested, **kwargs)]


@pytest.fixture(autouse=True)
def _the_random_stream_as_it_was() -> Iterator[None]:
    """These tests seed the process's generator: the tests that run after
    them in the worker get the stream they would have had."""
    state = random.getstate()
    yield
    random.setstate(state)


# The random generator's own search, and the tree-guided search in its
# generations 1 and 2 (it hands over to the random generator until the
# surrogate has seen two generations) and in generation 3 (its own generator).
@pytest.mark.parametrize(
    ("kind", "generation"),
    [
        (LFBOPatternSearch, 1),
        (LFBOTreeSearch, 1),
        (LFBOTreeSearch, 2),
        (LFBOTreeSearch, 3),
    ],
)
# A backend that leaves the proposals alone, and one that projects them.
@pytest.mark.parametrize("projected", [False, True])
def test_a_search_proposes_what_it_proposed_from_the_same_draws(
    kind: type[LFBOPatternSearch], generation: int, projected: bool
) -> None:
    project = _project if projected else (lambda base, requested, **kwargs: requested)
    seed = 11 + generation
    base = _random_flat(random.Random(seed))
    random.seed(seed)
    proposals = _search(kind, generation, project)._generate_neighbors(base)
    drawn = random.getstate()
    random.seed(seed)
    with _as_it_was():
        reference = _search(kind, generation, _copied(project))
        expected = reference._generate_neighbors(base)
    assert proposals
    assert _keys(proposals) == _keys(expected)
    assert drawn == random.getstate()


def test_a_proposal_the_backend_changed_is_scored_by_its_own_encoding() -> None:
    # One tree that splits on the letter (field 4) and prefers configs whose
    # boolean (field 5) is off.  ``_project`` turns the boolean off for the
    # letter "b": that candidate is another config than the one requested, and
    # is encoded whole, so the tree sees its boolean and picks it.
    letter, boolean = (
        sum(field.dim() for field in _FIELDS[:index]) for index in (4, 5)
    )

    class Tree:
        tree_ = SimpleNamespace(feature=np.array([letter]))

        def decision_path(self, _encoded: np.ndarray) -> SimpleNamespace:
            return SimpleNamespace(indices=np.array([0]))

        def predict_proba(self, encoded: np.ndarray) -> np.ndarray:
            scores = np.where(encoded[:, boolean] == 0.0, 1.0, 0.5)
            return np.column_stack((1.0 - scores, scores))

    base = _random_flat(random.Random(7))
    base[4:6] = ["a", True]

    def proposals(as_it_was: bool) -> tuple[list[Hashable], object]:
        project = _copied(_project) if as_it_was else _project
        search = _search(LFBOTreeSearch, 3, project)
        search.surrogate = SimpleNamespace(estimators_=[Tree()])
        random.seed(7)
        with _as_it_was() if as_it_was else contextlib.nullcontext():
            result = search._generate_neighbors(base)
        assert result and all(flat[4:6] == ["b", False] for flat in result)
        return _keys(result), random.getstate()

    assert proposals(False) == proposals(True)


def test_the_tree_generator_takes_no_key_for_a_proposal_left_alone() -> None:
    # A backend that hands every request back as it is: the generator sees
    # that without the keys of the two configs.  What is left is one
    # comparison with the base config a trial, two keys.
    taken = 0
    key_of = _config_value_key

    def counted(value: object) -> Hashable:
        nonlocal taken
        taken += 1
        return key_of(value)

    search = _search(LFBOTreeSearch, 3, lambda base, requested, **kwargs: requested)
    random.seed(5)
    with patch.object(surrogate_pattern_search, "_config_value_key", counted):
        proposals = search._generate_neighbors(_random_flat(random.Random(5)))
    assert proposals
    assert taken == 2 * search.num_neighbors
