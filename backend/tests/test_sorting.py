"""Tests for weighted card/tag match routing and ordered recognitions."""
import math
import unittest

from src.domain.sorting import (
    BagRouter,
    Card,
    RoutingError,
    Tag,
    route_bag,
    _enumerate_matchings,
)


class RoutingTests(unittest.TestCase):
    def setUp(self):
        # Two cards, two tags in different boxes.
        self.cards = [
            Card("c1", {"A": 0.9, "B": 0.1}),
            Card("c2", {"A": 0.4, "B": 0.6}),
        ]
        self.tags = [Tag("t1", "A"), Tag("t2", "B")]

    def test_perfect_matching_weights_and_marginals(self):
        result = route_bag("bag-1", self.cards, self.tags, 0.8)
        # Two perfect matchings:
        # c1->t1(A), c2->t2(B): 0.9 * 0.6 = 0.54
        # c1->t2(B), c2->t1(A): 0.1 * 0.4 = 0.04
        self.assertEqual(result.matchings, 2)
        self.assertAlmostEqual(result.total_weight, 0.58, places=12)
        self.assertAlmostEqual(result.marginals["c1"]["A"], 0.54 / 0.58, places=6)
        self.assertAlmostEqual(result.marginals["c1"]["B"], 0.04 / 0.58, places=6)
        self.assertAlmostEqual(result.marginals["c2"]["B"], 0.54 / 0.58, places=6)
        # 0.54/0.58 = 0.931... clears 0.8 for both cards.
        sealed = {item.card: item for item in result.sealed}
        self.assertEqual(sealed["c1"].box, "A")
        self.assertEqual(sealed["c2"].box, "B")
        self.assertEqual(result.unsealed, [])
        # Marginal rows form a distribution per card.
        for rows in result.marginals.values():
            self.assertTrue(math.isclose(sum(rows.values()), 1.0, abs_tol=1e-6))

    def test_confidence_line_blocks_sealing(self):
        cards = [
            Card("c1", {"A": 0.5, "B": 0.5}),
            Card("c2", {"A": 0.5, "B": 0.5}),
        ]
        result = route_bag("bag-1", cards, self.tags, 0.8)
        self.assertEqual(result.sealed, [])
        self.assertEqual(sorted(result.unsealed), ["c1", "c2"])
        # A 0.5 line still seals on the tie-break rule.
        self.assertEqual(len(route_bag("bag-1", cards, self.tags, 0.5).sealed), 2)

    def test_shared_box_tags_are_swappable(self):
        # Both tags point at box A: every card is in box A in every matching.
        tags = [Tag("t1", "A"), Tag("t2", "A")]
        result = route_bag("bag-2", self.cards, tags, 0.99)
        self.assertEqual(result.matchings, 2)
        self.assertEqual({sealing.box for sealing in result.sealed}, {"A"})
        self.assertEqual(len(result.sealed), 2)

    def test_zero_probability_pairing_is_impossible(self):
        cards = [
            Card("c1", {"A": 1.0, "B": 0.0}),
            Card("c2", {"A": 1.0, "B": 0.0}),
        ]
        tags = [Tag("t1", "A"), Tag("t2", "B")]
        # Only one feasible matching: c2 cannot take B... actually c1 also
        # cannot take B, so the B tag has no eligible card -> no matching.
        with self.assertRaises(RoutingError):
            route_bag("bag-3", cards, tags, 0.8)

        # Giving one card a B probability leaves a unique matching.
        cards[1] = Card("c2", {"A": 0.2, "B": 0.8})
        result = route_bag("bag-3", cards, tags, 0.5)
        self.assertEqual(result.matchings, 1)
        self.assertEqual(result.assignment, {"c1": "t1", "c2": "t2"})

    def test_validation(self):
        with self.assertRaises(RoutingError):
            route_bag("x", [Card("c", {"A": 1.0})], [], 0.8)
        with self.assertRaises(RoutingError):
            route_bag("x", [Card("c", {"A": 1.0})],
                      [Tag("t1", "A"), Tag("t2", "A")], 0.8)
        many = [Card(f"c{i}", {"A": 1.0}) for i in range(9)]
        with self.assertRaises(RoutingError):
            route_bag("x", many, [Tag(f"t{i}", "A") for i in range(9)], 0.8)
        with self.assertRaises(RoutingError):
            route_bag("x", [Card("dup", {"A": 1.0}), Card("dup", {"A": 1.0})],
                      [Tag("t1", "A"), Tag("t2", "A")], 0.8)


class RecognitionTests(unittest.TestCase):
    def setUp(self):
        # Three cards, three tags; A appears twice, B once.  c3 is the only
        # card whose classifier mass favours B strongly enough to seal there.
        self.cards = [
            Card("c1", {"A": 0.9, "B": 0.1}),
            Card("c2", {"A": 0.8, "B": 0.2}),
            Card("c3", {"A": 0.2, "B": 0.8}),
        ]
        self.tags = [Tag("t1", "A"), Tag("t2", "A"), Tag("t3", "B")]
        self.router = BagRouter("bag-9", self.cards, self.tags, 0.75)

    def test_initial_routing_then_recognition_pins_tag(self):
        before = self.router.current
        self.assertGreaterEqual(before.matchings, 1)
        result = self.router.recognize(1, "req-1", "c3", "t3")
        self.assertTrue(result.accepted)
        # The pinned tag appears on the pinned card in every remaining matching.
        for _weight, assignment in _enumerate_matchings(
            self.router.cards, self.router.tags,
            self.router.fixed_tags, self.router.sealed_boxes,
        ):
            self.assertEqual(assignment["c3"], "t3")
        self.assertEqual(self.router.fixed_tags["c3"], "t3")

    def test_sealed_card_stays_in_its_box_but_tag_can_swap_within_box(self):
        # c3 carries the strongest B mass and seals into box B.
        sealed_before = {s.card: s.box for s in self.router.current.sealed}
        self.assertEqual(sealed_before.get("c3"), "B")
        # Recognise c3 with t3 (the B tag): legal and keeps the box.
        ok = self.router.recognize(1, "req-1", "c3", "t3")
        self.assertTrue(ok.accepted)
        self.assertEqual(self.router.sealed_boxes["c3"], "B")

        # A fresh router: try to move the sealed B card onto an A tag.
        router = BagRouter("bag-9", self.cards, self.tags, 0.75)
        blocked = router.recognize(1, "req-1", "c3", "t1")
        # Sealing lock forbids leaving box B, so no matching survives and the
        # recognition is rejected while prior seals remain untouched.
        self.assertFalse(blocked.accepted)
        self.assertEqual(router.sealed_boxes["c3"], "B")
        self.assertNotIn("c3", router.fixed_tags)

    def test_infeasible_recognition_is_rolled_back(self):
        # c1 is sealed into A; pinning it to the B tag breaks every matching.
        first = self.router.recognize(1, "req-1", "c1", "t3")
        self.assertFalse(first.accepted)
        # Nothing was committed: no fixed tag, original seals preserved.
        self.assertEqual(self.router.fixed_tags, {})
        self.assertEqual(self.router.sealed_boxes["c1"], "A")

        # A feasible event afterwards still applies in ledger order.
        second = self.router.recognize(2, "req-2", "c1", "t1")
        self.assertTrue(second.accepted)
        self.assertEqual(self.router.fixed_tags, {"c1": "t1"})

    def test_retry_returns_same_outcome_and_does_not_reseal(self):
        first = self.router.recognize(1, "req-7", "c1", "t1")
        sealed_snapshot = dict(self.router.sealed_boxes)
        retry = self.router.recognize(99, "req-7", "c1", "t1")
        self.assertIs(retry, first)
        self.assertEqual(self.router.sealed_boxes, sealed_snapshot)
        self.assertEqual(len(self.router._events), 1)

    def test_events_must_follow_ledger_order(self):
        self.router.recognize(2, "req-1", "c1", "t1")
        with self.assertRaises(RoutingError):
            self.router.recognize(1, "req-2", "c2", "t2")

    def test_unknown_card_or_tag_rejected(self):
        with self.assertRaises(RoutingError):
            self.router.recognize(1, "req-x", "ghost", "t1")
        with self.assertRaises(RoutingError):
            self.router.recognize(1, "req-x", "c1", "ghost")

    def test_readback_reports_every_card_by_bag(self):
        self.router.recognize(1, "req-1", "c3", "t3")
        report = self.router.readback()
        self.assertEqual(report["bag"], "bag-9")
        self.assertEqual(len(report["cards"]), 3)
        self.assertEqual(
            sorted(row["card"] for row in report["cards"]),
            ["c1", "c2", "c3"],
        )
        by_card = {row["card"]: row for row in report["cards"]}
        self.assertTrue(by_card["c3"]["sealed"])
        self.assertEqual(by_card["c3"]["box"], "B")
        self.assertEqual(by_card["c3"]["recognised_tag"], "t3")
        self.assertIn("marginals", by_card["c1"])

    def test_three_card_matching_enumeration(self):
        # Uniform probabilities: all 3! = 6 matchings feasible and equal weight.
        cards = [Card(f"c{i}", {"A": 0.5, "B": 0.5}) for i in range(1, 4)]
        result = route_bag("u", cards, self.tags, 0.8)
        self.assertEqual(result.matchings, 6)
        # Two A tags and one B tag: every card has marginal 2/3 for A.
        for card in ("c1", "c2", "c3"):
            self.assertAlmostEqual(result.marginals[card]["A"], 2 / 3, places=6)
            self.assertAlmostEqual(result.marginals[card]["B"], 1 / 3, places=6)


if __name__ == "__main__":
    unittest.main()
