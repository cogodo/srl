import numpy as np
from enum import Enum
# from numba import njit


# every other for convenient math
class Suits(Enum):
    HEARTS = 0
    SPADES = 1
    DIAMONDS = 2
    CLUBS = 3

class Solitaire():
    def __init__(self, seed=None):
        if seed is not None:
            rng = np.random.default_rng(seed)
        else:
            rng = np.random.default_rng()

        deck = np.arange(52, dtype=np.int8)
        rng.shuffle(deck)

        #static sizes for predictability + make the compiler happy (probably)
        self.foundations = np.full((4,), -1, dtype=np.int8)
        self.tableau = np.full((7, 19), -1, dtype=np.int8)
        self.face_up = np.zeros((7, 19), dtype=bool)
        self.waste = np.full((24,), -1, dtype=np.int8)

        # init deal
        deal_mask = np.tri(7, 19, dtype=bool)
        self.tableau[deal_mask] = deck[:28]
        self.stock = np.full((24,), -1, dtype=np.int8)
        self.stock[:24] = deck[28:]
        # def face up cards
        self.face_up[np.arange(7), np.arange(7)] = True

        self.stock_top = 23
        self.waste_top = -1

    def deal(self):
        # deal 3 cards if possible
        n = min(3, self.stock_top + 1)
        if n == 0:
            if self.waste_top == -1:
                return
            # reset stock + waste
            self.stock[:self.waste_top + 1] = self.waste[self.waste_top::-1]
            self.waste[:] = -1
            self.stock_top = self.waste_top
            self.waste_top = -1
            return
        cards = self.stock[self.stock_top - n + 1:self.stock_top + 1]
        self.stock[self.stock_top - n + 1:self.stock_top + 1] = -1
        self.stock_top -= n
        self.waste[self.waste_top + 1:self.waste_top + 1 + n] = cards
        self.waste_top += n

    # @njit
    def get_legal_moves(self):
        #TODO consider caching ops + putting it all in np vecs
        legal_moves = set()
        empty_piles = np.where(self.tableau[:, 0] == -1)[0]

        # case 1: waste card can go into the foundation
        if self.waste_top >= 0 and self.waste[self.waste_top] != -1 and self.foundations[self.waste[self.waste_top] // 13] == self.waste[self.waste_top] % 13 - 1:
            legal_moves.add(("waste_to_foundation",))

        # case 2: we can deal / reset stock
        if self.stock_top >= 0 or self.waste_top >= 0:
            legal_moves.add(("deal",))

        # case 3: can put waste card onto tableau
        if self.waste_top >= 0:
            for i in range(len(self.tableau)):
                candidate = self.waste[self.waste_top]
                target_idx = self._pile_top(i)
                target_card = self.tableau[i, target_idx]
                if target_card == ((candidate + 13) % 52) + 1 or target_card == ((candidate + 39) % 52) + 1:
                    legal_moves.add(("waste_to_tableau", i))
        
        # case 4: can put tableau card onto foundation
        for i in range(len(self.tableau)): 
            if i in empty_piles:
                    continue
            candidate = self.tableau[i, self._pile_top(i)]
            suit = candidate // 13
            if candidate % 13 == (self.foundations[suit] + 1):
                legal_moves.add(("tableau_to_foundation", i))

        # case 5: can move tableau cards to other tableau card
        for i in range(len(self.tableau)):
            if i in empty_piles:
                continue
            for k in range(len(self.tableau[i])):
                if self.face_up[i, k]:
                    for j in range(len(self.tableau)):
                        if j in empty_piles or i == j:
                            continue
                        target = self._pile_top(j)
                        if self.face_up[j, target]:
                            if (self.tableau[j, target] == ((self.tableau[i, k] + 13) % 52) + 1 
                            or self.tableau[j, target] == ((self.tableau[i, k] + 39) % 52) + 1):
                                legal_moves.add(("tableau_to_tableau", i, k, j))

        # case 6: empty piles and king on tableau
        if len(empty_piles) > 0:
            for i in range(7):
                for k in range(19):
                    if self.face_up[i, k] and self.tableau[i, k] % 13 == 12:
                        for j in empty_piles:
                            if i != j:
                                legal_moves.add(("tableau_to_tableau", i, k, j))

        # case 7: empty piles and king in waste
        if self.waste_top >= 0 and self.waste[self.waste_top] % 13 == 12:
            for i in empty_piles:
                legal_moves.add(("waste_to_tableau", i))

        # case 8: foundation card back to tableau
        for suit in range(4):
            if self.foundations[suit] < 0:
                continue
            card = self.foundations[suit] + suit * 13
            for i in range(7):
                if i in empty_piles:
                    if card % 13 == 12:
                        legal_moves.add(("foundation_to_tableau", suit, i))
                    continue
                target_idx = self._pile_top(i)
                target_card = self.tableau[i, target_idx]
                if (target_card == ((card + 13) % 52) + 1
                or target_card == ((card + 39) % 52) + 1):
                    legal_moves.add(("foundation_to_tableau", suit, i))

        return legal_moves

    def apply_move(self, move):
        match move[0]:
            case "deal":
                self.deal()

            case "waste_to_tableau":
                dest = move[1]
                card = self.waste[self.waste_top]
                self.waste[self.waste_top] = -1
                self.waste_top -= 1
                dest_idx = self._pile_top(dest) + 1
                self.tableau[dest, dest_idx] = card
                self.face_up[dest, dest_idx] = True

            case "waste_to_foundation":
                card = self.waste[self.waste_top]
                self.waste[self.waste_top] = -1
                self.waste_top -= 1
                suit = card // 13
                self.foundations[suit] += 1

            case "tableau_to_foundation":
                src = move[1]
                top = self._pile_top(src)
                card = self.tableau[src, top]
                self.tableau[src, top] = -1
                self.face_up[src, top] = False
                suit = card // 13
                self.foundations[suit] += 1
                self._auto_flip(src)
                
            case "foundation_to_tableau":
                suit, dest = move[1], move[2]
                card = self.foundations[suit] + suit * 13
                self.foundations[suit] -= 1
                dest_idx = self._pile_top(dest) + 1
                self.tableau[dest, dest_idx] = card
                self.face_up[dest, dest_idx] = True

            case "tableau_to_tableau":
                src, card_idx, dest = move[1], move[2], move[3]
                # move cards from src[card_idx:] to dest
                top = self._pile_top(src)
                cards = self.tableau[src, card_idx:top+1]
                
                self.face_up[src, card_idx:top+1] = False
                dest_idx = self._pile_top(dest) + 1
                self.tableau[dest, dest_idx:dest_idx+len(cards)] = cards
                self.face_up[dest, dest_idx:dest_idx+len(cards)] = True
                self._auto_flip(src)

    def _pile_top(self, pile_idx):
        if self.tableau[pile_idx, 0] == -1:
            return -1
        if self.tableau[pile_idx, -1] != -1:
            return 18
        return np.argmax(self.tableau[pile_idx] == -1) - 1

    def _auto_flip(self, pile_idx):
        top = self._pile_top(pile_idx)
        if top == -1:
            return
        if not self.face_up[pile_idx, top]:
            self.face_up[pile_idx, top] = True

    def is_won(self):
        return np.all(self.foundations == 12)

    def get_state(self):
        return {
            "tableau": np.where(self.face_up, self.tableau, -1),
            "foundations": self.foundations,
            "stock": self.stock,
            "waste": self.waste
        }





