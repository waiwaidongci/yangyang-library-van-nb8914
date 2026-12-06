"""End-to-end walkthrough of the card/tag routing story.

Run with:  python -m scripts.demo_sorting
"""
from src.domain.sorting import BagRouter, Card, Tag


def main():
    # Bag 7: three cards and three tags; box A has two tags, box B one.
    bag7 = BagRouter(
        "bag-7",
        cards=[
            Card("van-001", {"schedule-change": 0.90, "return-handoff": 0.08,
                             "accessible-reading": 0.02}),
            Card("van-002", {"schedule-change": 0.75, "return-handoff": 0.20,
                             "accessible-reading": 0.05}),
            Card("van-003", {"schedule-change": 0.15, "return-handoff": 0.80,
                             "accessible-reading": 0.05}),
        ],
        tags=[Tag("tag-1", "schedule-change"), Tag("tag-2", "schedule-change"),
              Tag("tag-3", "return-handoff")],
        confidence_line=0.75,
    )
    # Bag 8: two cards, two boxes, deliberately ambiguous.
    bag8 = BagRouter(
        "bag-8",
        cards=[
            Card("van-010", {"schedule-change": 0.55, "return-handoff": 0.40,
                             "accessible-reading": 0.05}),
            Card("van-011", {"schedule-change": 0.45, "return-handoff": 0.50,
                             "accessible-reading": 0.05}),
        ],
        tags=[Tag("tag-4", "schedule-change"), Tag("tag-5", "return-handoff")],
        confidence_line=0.75,
    )

    for router in (bag7, bag8):
        initial = router.current
        print(f"== {router.bag}: {initial.matchings} feasible matchings, "
              f"total weight {initial.total_weight:.6f}")
        for sealing in initial.sealed:
            print(f"   sealed {sealing.card} -> {sealing.box} "
                  f"(posterior {sealing.confidence:.4f})")
        print(f"   unsealed: {initial.unsealed}")

    # Ledger order: recognitions arrive concurrently; sequence decides order.
    events = [
        (1, "req-1001", "van-003", "tag-3", bag7),   # pins the return-handoff card
        (2, "req-1002", "van-001", "tag-3", bag7),   # infeasible: sealed A card onto B tag
        (3, "req-1001", "van-003", "tag-3", bag7),   # retry of req-1001, must be idempotent
        (4, "req-1003", "van-010", "tag-4", bag8),   # resolves the ambiguous bag
    ]
    for sequence, request_id, card, tag, router in events:
        outcome = router.recognize(sequence, request_id, card, tag)
        status = "accepted" if outcome.accepted else f"rejected ({outcome.reason})"
        print(f"event #{sequence} {request_id}: {card}~{tag} on {router.bag} -> {status}")

    for router in (bag7, bag8):
        print(f"\n-- readback {router.bag}")
        report = router.readback()
        for row in report["cards"]:
            place = row["box"] if row["sealed"] else "unsealed"
            extra = f" recognised={row['recognised_tag']}" if row["recognised_tag"] else ""
            print(f"   {row['card']}: {place}, tag {row['tag']}{extra}")


if __name__ == "__main__":
    main()
