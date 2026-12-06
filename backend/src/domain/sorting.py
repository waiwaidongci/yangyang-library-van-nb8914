"""Weighted perfect-match routing for recovered library cards and box tags.

A bag mixes loose cards with the tags recovered from the same van trip.
Every card must end with exactly one tag and every tag with exactly one card
(a perfect matching).  The legacy multinomial classifier only speaks in
card-to-box probabilities, so each possible card/tag pairing inherits the
probability the classifier gave the tag's box.  A full matching is weighted by
the product of those pairing probabilities.

A card is sealed into a box only when the matchings that place the card in that
box, summed and divided by the weight of every feasible matching, reach the
confidence line.  A recognition pins a card to a concrete tag number; the whole
bag is then recomputed while already sealed cards stay in their boxes (tags may
still be swapped between cards that share a box).  A recognition that leaves no
feasible matching is rejected wholesale.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations

EPSILON = 1e-12
MAX_CARDS = 8


class RoutingError(ValueError):
    """Raised when a bag or an event cannot satisfy the routing contract."""


@dataclass(frozen=True)
class Tag:
    """A physical tag: its serial number and the box name printed on it."""

    number: str
    box: str


@dataclass
class Card:
    """A card with the classifier's probability for every known box."""

    number: str
    box_probabilities: dict[str, float]


@dataclass
class Sealing:
    """A card that has passed the confidence line for one box."""

    card: str
    box: str
    confidence: float


@dataclass
class RoutingResult:
    """Outcome of recomputing one bag.

    ``marginals`` maps each card to the posterior mass of every box.
    ``matchings`` is the number of feasible perfect matchings; ``total_weight``
    is the sum of their products of classifier probabilities.
    """

    bag: str
    total_weight: float
    matchings: int
    marginals: dict[str, dict[str, float]]
    sealed: list[Sealing]
    unsealed: list[str]
    assignment: dict[str, str] = field(default_factory=dict)


@dataclass
class RecognitionResult:
    """Outcome of a recognition event, including a rejected one."""

    sequence: int
    request_id: str
    card: str
    tag: str
    accepted: bool
    reason: str | None
    routing: RoutingResult | None


@dataclass
class _Event:
    sequence: int
    request_id: str
    card: str
    tag: str


def _validate_bag(bag: str, cards: list[Card], tags: list[Tag]) -> None:
    if not cards:
        raise RoutingError(f"Bag {bag!r} must contain at least one card.")
    if len(cards) > MAX_CARDS:
        raise RoutingError(f"Bag {bag!r} holds at most {MAX_CARDS} cards, got {len(cards)}.")
    if len(cards) != len(tags):
        raise RoutingError(
            f"Bag {bag!r} has {len(cards)} cards but {len(tags)} tags; one tag per card is required."
        )
    card_numbers = [card.number for card in cards]
    if len(set(card_numbers)) != len(card_numbers):
        raise RoutingError(f"Bag {bag!r} has duplicate card numbers.")
    tag_numbers = [tag.number for tag in tags]
    if len(set(tag_numbers)) != len(tag_numbers):
        raise RoutingError(f"Bag {bag!r} has duplicate tag numbers.")
    known_boxes = {tag.box for tag in tags}
    for card in cards:
        probs = card.box_probabilities
        if not probs:
            raise RoutingError(f"Card {card.number!r} has no classifier probabilities.")
        if any(value < 0.0 or value > 1.0 for value in probs.values()):
            raise RoutingError(f"Card {card.number!r} probabilities must lie in [0, 1].")
        if all(probs.get(box, 0.0) <= EPSILON for box in known_boxes):
            raise RoutingError(
                f"Card {card.number!r} has zero probability for every box in bag {bag!r}."
            )


def _box_of_tag(tags: list[Tag], tag_number: str) -> str:
    for tag in tags:
        if tag.number == tag_number:
            return tag.box
    raise RoutingError(f"Tag {tag_number!r} is not part of this bag.")


def _enumerate_matchings(
    cards: list[Card],
    tags: list[Tag],
    fixed_tags: dict[str, str],
    sealed_boxes: dict[str, str],
) -> list[tuple[float, dict[str, str]]]:
    """Enumerate feasible perfect matchings under recognition and sealing locks.

    ``fixed_tags`` pins a card to a concrete tag (a recognition).
    ``sealed_boxes`` pins a card to a box while tags may still be swapped among
    the cards sharing that box.
    """
    tag_index = {tag.number: index for index, tag in enumerate(tags)}
    card_index = {card.number: index for index, card in enumerate(cards)}
    # A recognised tag cannot be offered to any other card, and a recognised
    # card only keeps its pinned tag.
    reserved_tags = set(fixed_tags.values())
    free_cards = [card.number for card in cards if card.number not in fixed_tags]
    free_tags = [tag.number for tag in tags if tag.number not in reserved_tags]

    matchings: list[tuple[float, dict[str, str]]] = []
    for permutation in permutations(free_tags):
        assignment = dict(fixed_tags)
        for card_number, tag_number in zip(free_cards, permutation):
            assignment[card_number] = tag_number
        weight = 1.0
        feasible = True
        for card in cards:
            tag_number = assignment[card.number]
            tag = tags[tag_index[tag_number]]
            if card.number in sealed_boxes and sealed_boxes[card.number] != tag.box:
                feasible = False
                break
            probability = card.box_probabilities.get(tag.box, 0.0)
            if probability <= EPSILON:
                feasible = False
                break
            weight *= probability
        if feasible:
            matchings.append((weight, assignment))
    # Sanity check: every card and tag appears exactly once.
    for _weight, assignment in matchings:
        assert len(assignment) == len(cards)
        assert sorted(assignment) == sorted(card_index)
        assert sorted(assignment.values()) == sorted(tag_index)
    return matchings


def _route(
    bag: str,
    cards: list[Card],
    tags: list[Tag],
    confidence_line: float,
    fixed_tags: dict[str, str],
    sealed_boxes: dict[str, str],
) -> RoutingResult:
    if not 0.0 <= confidence_line <= 1.0:
        raise RoutingError("confidence_line must lie in [0, 1].")
    matchings = _enumerate_matchings(cards, tags, fixed_tags, sealed_boxes)
    total_weight = sum(weight for weight, _ in matchings)
    if total_weight <= EPSILON:
        raise RoutingError(f"Bag {bag!r} admits no feasible card/tag matching.")

    boxes = sorted({tag.box for tag in tags})
    mass: dict[str, dict[str, float]] = {
        card.number: {box: 0.0 for box in boxes} for card in cards
    }
    best: tuple[float, dict[str, str]] | None = None
    for weight, assignment in matchings:
        for card in cards:
            box = _box_of_tag(tags, assignment[card.number])
            mass[card.number][box] += weight
        if best is None or weight > best[0]:
            best = (weight, dict(assignment))

    marginals = {
        card.number: {box: mass[card.number][box] / total_weight for box in boxes}
        for card in cards
    }
    sealed: list[Sealing] = []
    unsealed: list[str] = []
    for card in cards:
        number = card.number
        if number in sealed_boxes:
            box = sealed_boxes[number]
            sealed.append(Sealing(number, box, round(marginals[number][box], 6)))
            continue
        box, posterior = max(marginals[number].items(), key=lambda item: (item[1], item[0]))
        if posterior + EPSILON >= confidence_line:
            sealed.append(Sealing(number, box, round(posterior, 6)))
        else:
            unsealed.append(number)
    return RoutingResult(
        bag=bag,
        total_weight=total_weight,
        matchings=len(matchings),
        marginals={number: {box: round(value, 6) for box, value in rows.items()}
                   for number, rows in marginals.items()},
        sealed=sealed,
        unsealed=unsealed,
        assignment=best[1] if best else {},
    )


def route_bag(bag: str, cards: list[Card], tags: list[Tag], confidence_line: float) -> RoutingResult:
    """Compute weighted matchings and seal every card that clears the line."""
    _validate_bag(bag, cards, tags)
    return _route(bag, cards, tags, confidence_line, {}, {})


class BagRouter:
    """Stateful, ordered handling of recognitions and idempotent retries.

    Events are applied in ledger order.  A retried ``request_id`` returns the
    recorded outcome instead of recomputing, so a retry never seals a card a
    second time.
    """

    def __init__(self, bag: str, cards: list[Card], tags: list[Tag], confidence_line: float):
        _validate_bag(bag, cards, tags)
        self.bag = bag
        self.cards = list(cards)
        self.tags = list(tags)
        self.confidence_line = confidence_line
        self.fixed_tags: dict[str, str] = {}
        self.sealed_boxes: dict[str, str] = {}
        self._events: list[_Event] = []
        self._results: dict[str, RecognitionResult] = {}
        self.current = route_bag(bag, cards, tags, confidence_line)
        for sealing in self.current.sealed:
            self.sealed_boxes[sealing.card] = sealing.box

    def recognize(self, sequence: int, request_id: str, card: str, tag: str) -> RecognitionResult:
        """Apply one station-staff recognition in arrival order."""
        if request_id in self._results:
            return self._results[request_id]
        if self._events and sequence <= self._events[-1].sequence:
            raise RoutingError(
                f"Event sequence {sequence} arrives after {self._events[-1].sequence}; "
                "recognitions are processed in ledger order."
            )
        if card not in {item.number for item in self.cards}:
            raise RoutingError(f"Card {card!r} is not part of bag {self.bag!r}.")
        if tag not in {item.number for item in self.tags}:
            raise RoutingError(f"Tag {tag!r} is not part of bag {self.bag!r}.")
        event = _Event(sequence, request_id, card, tag)

        candidate_fixed = dict(self.fixed_tags)
        candidate_fixed[card] = tag
        try:
            result = _route(
                self.bag, self.cards, self.tags, self.confidence_line,
                candidate_fixed, self.sealed_boxes,
            )
        except RoutingError as error:
            rejected = RecognitionResult(
                sequence=sequence, request_id=request_id, card=card, tag=tag,
                accepted=False, reason=str(error), routing=None,
            )
            self._events.append(event)
            self._results[request_id] = rejected
            return rejected

        self.fixed_tags = candidate_fixed
        self.current = result
        for sealing in result.sealed:
            self.sealed_boxes.setdefault(sealing.card, sealing.box)
        accepted = RecognitionResult(
            sequence=sequence, request_id=request_id, card=card, tag=tag,
            accepted=True, reason=None, routing=result,
        )
        self._events.append(event)
        self._results[request_id] = accepted
        return accepted

    def readback(self) -> dict[str, object]:
        """Report where every card currently sits, grouped by bag."""
        rows = []
        for card in self.cards:
            number = card.number
            box = self.sealed_boxes.get(number)
            rows.append({
                "card": number,
                "box": box,
                "sealed": number in self.sealed_boxes,
                "tag": self.current.assignment.get(number),
                "marginals": self.current.marginals[number],
                "recognised_tag": self.fixed_tags.get(number),
            })
        return {
            "bag": self.bag,
            "confidence_line": self.confidence_line,
            "sealed_cards": len(self.sealed_boxes),
            "unsealed_cards": list(self.current.unsealed),
            "cards": rows,
        }
