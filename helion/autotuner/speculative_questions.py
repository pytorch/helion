"""Answer a procedure's questions several at a time, as it asks them one at a
time.

``Backend.simplified_selected_config`` asks ``same_source`` about one config
after another, and which config it asks about next depends on the answers it
had. Each answer is a render: for a CuTe kernel whose selection sets 786
load-eviction slots, every one of them live, that is 787 renders of about
100 s, one after another. :func:`answer_in_waves` gets the same answers in
waves of renders that run at the same time.

The procedure is a function of its answers alone, so it is run again from
its start, against the answers known so far, as often as needed. The first
question of a run whose answer is not known is the procedure's next
question. The questions after it depend on that answer and on later ones,
so the run goes on with guessed answers and collects the questions it asks
on the way, up to ``width`` more: the wave. This process answers the first
question while workers render the wave; then the procedure runs again.

A question takes an answer only where the run asks it with every earlier
answer known, from a render of that very config, so every answer the
procedure acts on is the one it has when it asks one question at a time.
The last run knows every answer it asks for: it is the procedure asked one
question at a time, with the same questions in the same order and the same
result. A wrong guess costs the renders of the questions after it, which
are asked again from where the answers lead; a right one saves their turns.
Every wave answers at least its first question. Where the procedure ends on
that answer, nothing the wave's renders say can change what it returns,
and they are not waited for.

The guess for a question: it changes some settings of the config it would
follow on its path, the last config before it answered (or guessed) yes, or
the procedure's own config (an entry of a list setting counts as a setting
of its own). It is guessed yes where a render answered yes to a question
that made each of those changes, and no otherwise. A procedure that resets
settings one at a time or in groups and keeps the resets that leave the
code as it is gets yes for the resets that were found inert, from renders
of questions that were asked off its path as well, and no for the rest, as
when every setting is live. A guess decides only which configs render
ahead, never an answer.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING
from typing import Callable
from typing import TypeVar

from ..runtime.config import _config_key
from ..runtime.config import _config_value_key

if TYPE_CHECKING:
    from collections.abc import Hashable

    from ..runtime.config import Config

_T = TypeVar("_T")

# A setting that a config does not have (``_changes``).
_ABSENT = object()


class _EndRun(BaseException):
    """Ends a run of the procedure early: its wave is full, or it asks past
    the answers known. (Not an ``Exception``, which the procedure may
    catch.)"""


def _settings(config: Config) -> dict[Hashable, Hashable]:
    """``config``'s settings by name, and the entries of a list setting
    each by its name and index."""
    settings: dict[Hashable, Hashable] = {}
    for name, value in config.config.items():
        if type(value) is list:
            settings[name] = (list, len(value))
            for index, item in enumerate(value):
                settings[name, index] = _config_value_key(item)
        else:
            settings[name] = _config_value_key(value)
    return settings


def _changes(base: Config, config: Config) -> frozenset[tuple[Hashable, Hashable]]:
    """The settings ``config`` gives other values than ``base``, with those
    values."""
    old, new = _settings(base), _settings(config)
    return frozenset(
        (name, new.get(name, _ABSENT))
        for name in old.keys() | new.keys()
        if old.get(name, _ABSENT) != new.get(name, _ABSENT)
    )


def answer_in_waves(
    procedure: Callable[[Callable[[Config], bool]], _T],
    config: Config,
    *,
    width: int,
    answer: Callable[[Config, bool | None], bool],
    render: Callable[[list[Config], Callable[[], bool]], list[bool | None]],
    rendering: Callable[[], bool],
) -> _T:
    """What ``procedure(ask)`` returns when it asks its questions one at a
    time, with the answers found in waves of renders (module docstring).

    - ``procedure`` asks its questions through the function it is given and
      depends on nothing else; ``config`` is the config its first changes
      are made to (the selection).
    - ``answer(question, rendered)`` is the answer to a question the
      procedure asks in its turn, given what a worker's render of it said
      (``None`` where none said anything: the caller renders it itself).
      It is called once per question the procedure asks, in the
      procedure's order.
    - ``render(wave, meanwhile)`` renders the configs of ``wave`` (at most
      ``width``) in workers at the same time, calls ``meanwhile()`` while
      they run, and returns what each render said: whether the config
      renders to the code asked for, ``None`` where the render said
      nothing (it failed, it was not taken, there was no worker).
      ``meanwhile()`` answers the procedure's next question in its turn
      and returns whether the renders can still be used: where it returns
      ``False`` the procedure has ended on that answer, and ``render`` may
      stop its workers and say nothing for the configs it has not taken.
    - ``rendering()`` says whether a wave may start; where it does not, the
      procedure's next questions are answered in its turn without one (the
      budget, the workers' end).
    """
    # The answers to the procedure's questions so far, in its order.
    answers: list[bool] = []
    known: dict[Hashable, bool] = {}
    rendered: dict[Hashable, bool | None] = {}
    # The changes that were part of a question a render answered yes to.
    inert: set[tuple[Hashable, Hashable]] = set()

    def take(question: Config, said: bool | None) -> None:
        """The procedure's next answer, to ``question``, of which a worker's
        render ``said`` what it did."""
        known[_config_key(question)] = yes = answer(question, said)
        answers.append(yes)

    def run() -> tuple[list[_T], list[Config], dict[Hashable, Config]]:
        """Run the procedure once: what it returned (nothing where its
        wave filled first), the questions to answer next (its next
        question, then the wave) and the config each one would follow."""
        questions: list[Config] = []
        bases: dict[Hashable, Config] = {}
        base = config
        turn = 0

        def ask(question: Config) -> bool:
            nonlocal base, turn
            if not questions:
                # Every earlier answer is known: the procedure's turn. (A
                # question it asks again is answered again, as it is one
                # question at a time.)
                if turn == len(answers):
                    key = _config_key(question)
                    if key in known or key in rendered or not rendering():
                        take(question, rendered.get(key))
                if turn < len(answers):
                    turn += 1
                    if answers[turn - 1]:
                        base = question
                    return answers[turn - 1]
            # Past the first answer that is not known.
            key = _config_key(question)
            if key in known:
                guess = known[key]
            elif rendered.get(key) is not None:
                guess = bool(rendered[key])
            else:
                changes = _changes(base, question)
                guess = bool(changes) and changes <= inert
                if key not in rendered and key not in bases:
                    if len(questions) > width:
                        raise _EndRun
                    questions.append(question)
                    bases[key] = base
            if guess:
                base = question
            return guess

        try:
            return [procedure(ask)], questions, bases
        except _EndRun:
            return [], questions, bases

    def ended() -> bool:
        """Whether the procedure returns on the answers so far without
        another question (then the renders of a wave can no longer be used
        whatever they say)."""
        turn = 0

        def ask(question: Config) -> bool:
            nonlocal turn
            if turn == len(answers):
                raise _EndRun
            turn += 1
            return answers[turn - 1]

        try:
            procedure(ask)
        except _EndRun:
            return False
        return True

    def answer_first(first: Config) -> bool:
        """Answer ``first``, the procedure's next question, in its turn
        while workers render the wave; whether the wave's renders can still
        be used."""
        take(first, None)
        return not ended()

    while True:
        returned, questions, bases = run()
        if not questions:
            (result,) = returned
            return result
        first, *wave = questions
        if wave:
            said = render(wave, functools.partial(answer_first, first))
        else:
            take(first, None)
            said = []
        if answers[-1]:
            inert.update(_changes(bases[_config_key(first)], first))
        for question, yes in zip(wave, said, strict=True):
            key = _config_key(question)
            rendered[key] = yes
            if yes:
                inert.update(_changes(bases[key], question))
