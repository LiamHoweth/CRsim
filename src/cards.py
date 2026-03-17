from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
from typing import Deque, Dict, Iterable, List, Optional


@dataclass(frozen=True)
class Card:
    card_id: str
    level: int = 1


class Deck:
    def __init__(
        self,
        cards: Iterable[Card],
        *,
        rng: Optional[random.Random] = None,
        shuffle_on_init: bool = True,
    ) -> None:
        card_list = list(cards)
        if not card_list:
            raise ValueError("Deck cannot be empty")
        self._queue: Deque[Card] = deque(card_list)
        if shuffle_on_init:
            self.shuffle(rng or random.Random())

    def clone(self) -> "Deck":
        copied = Deck(self._queue, shuffle_on_init=False)
        return copied

    def __len__(self) -> int:
        return len(self._queue)

    def shuffle(self, rng: random.Random) -> None:
        cards = list(self._queue)
        rng.shuffle(cards)
        self._queue = deque(cards)

    def pop_top(self) -> Card:
        return self._queue.popleft()

    def push_bottom(self, card: Card) -> None:
        self._queue.append(card)

    def peek_top(self) -> Card:
        return self._queue[0]

    def as_list(self) -> List[Card]:
        return list(self._queue)


class Hand:
    def __init__(self, deck: Deck, size: int, preview_size: int = 1) -> None:
        if size < 1:
            raise ValueError("Hand size must be >= 1")
        self.deck = deck
        self.size = size
        self.preview_size = max(1, preview_size)
        self.cards: List[Card] = []
        self.preview: List[Card] = []
        self._fill_initial()

    def clone(self) -> "Hand":
        clone = Hand(self.deck.clone(), size=self.size, preview_size=self.preview_size)
        clone.cards = list(self.cards)
        clone.preview = list(self.preview)
        return clone

    def _fill_initial(self) -> None:
        self.cards = [self.deck.pop_top() for _ in range(self.size)]
        self._refresh_preview()

    def _refresh_preview(self) -> None:
        queue = self.deck.as_list()
        self.preview = queue[: self.preview_size]

    def play(self, hand_index: int) -> Card:
        if hand_index < 0 or hand_index >= len(self.cards):
            raise IndexError("Invalid hand index")
        played = self.cards[hand_index]
        replacement = self.deck.pop_top()
        self.cards[hand_index] = replacement
        self.deck.push_bottom(played)
        self._refresh_preview()
        return played

    def get(self, hand_index: int) -> Card:
        return self.cards[hand_index]

    def card_ids(self) -> List[str]:
        return [card.card_id for card in self.cards]

    def levels_by_id(self) -> Dict[str, int]:
        return {card.card_id: card.level for card in self.cards + self.preview}
