"""
Educational NFA-OBDD prototype inspired by:
"Fast, Memory-Efficient Regular Expression Matching with NFA-OBDDs"
Yang et al., Computer Networks, 2011.

Install dependency:
    python -m pip install dd

Run:
    python nfa_obdd_demo.py

This demo implements the paper's symbolic frontier update:
    G(y) = exists x, i . [ T(x, i, y) AND I_r(i) AND F(x) ]
Then renames y variables to x variables and checks whether the
frontier intersects the accepting-state set.

For clarity, the demo uses a small hand-built NFA that detects "BAD"
anywhere in a byte stream. It is an educational prototype, not the
paper's complete high-performance Snort/NIDS implementation.
"""

from math import ceil, log2

try:
    from dd.autoref import BDD
except ImportError:
    raise SystemExit(
        "Missing dependency 'dd'. Install it with:\n"
        "    python -m pip install dd"
    )


class NFAOBDD:
    def __init__(self, num_states, transitions, start_state, accepting_states):
        """
        transitions: iterable of (source_state, input_character, target_state)
        Input characters are single-byte ASCII characters.
        """
        self.num_states = num_states
        self.transitions = list(transitions)
        self.start_state = start_state
        self.accepting_states = set(accepting_states)

        self.state_bits = max(1, ceil(log2(max(2, num_states))))
        self.input_bits = 8  # one ASCII byte
        self.x_vars = [f"x{k}" for k in range(self.state_bits)]
        self.i_vars = [f"i{k}" for k in range(self.input_bits)]
        self.y_vars = [f"y{k}" for k in range(self.state_bits)]

        self.bdd = BDD()
        # Paper's preferred variable-group order: input, current state, next state.
        self.bdd.declare(*(self.i_vars + self.x_vars + self.y_vars))

        self.transition_relation = self._build_transition_relation()
        self.accepting_bdd = self._build_state_set(self.accepting_states)
        self.frontier = self._build_state_set({self.start_state})

    def _bits(self, value, width):
        return [(value >> k) & 1 for k in reversed(range(width))]

    def _cube(self, variables, value, width):
        bits = self._bits(value, width)
        assignment = {var: bool(bit) for var, bit in zip(variables, bits)}
        return self.bdd.cube(assignment)

    def _build_state_set(self, states):
        result = self.bdd.false
        for state in states:
            result |= self._cube(self.x_vars, state, self.state_bits)
        return result

    def _build_transition_relation(self):
        relation = self.bdd.false
        for source, symbol, target in self.transitions:
            if len(symbol) != 1 or ord(symbol) > 255:
                raise ValueError("Each transition symbol must be one ASCII byte.")
            term = (
                self._cube(self.x_vars, source, self.state_bits)
                & self._cube(self.i_vars, ord(symbol), self.input_bits)
                & self._cube(self.y_vars, target, self.state_bits)
            )
            relation |= term
        return relation

    def _symbol_bdd(self, symbol):
        if len(symbol) != 1 or ord(symbol) > 255:
            raise ValueError("Input must contain ASCII characters only.")
        return self._cube(self.i_vars, ord(symbol), self.input_bits)

    def _advance(self, symbol):
        # T(x,i,y) AND I_symbol(i) AND F(x)
        selected = (
            self.transition_relation
            & self._symbol_bdd(symbol)
            & self.frontier
        )

        # Existentially eliminate old state x and input symbol i.
        new_frontier_y = self.bdd.exist(self.x_vars + self.i_vars, selected)

        # Rename target-state variables y to current-state variables x.
        rename = {y: x for x, y in zip(self.x_vars, self.y_vars)}
        self.frontier = self.bdd.let(rename, new_frontier_y)

    def search(self, text):
        """Return (found, character_position), searching for an accepted substring."""
        # NIDS-style streaming: allow a fresh match to begin at every byte.
        found_positions = []
        for position, symbol in enumerate(text):
            # Add the start state to the active frontier at each byte.
            self.frontier |= self._build_state_set({self.start_state})
            self._advance(symbol)

            if (self.frontier & self.accepting_bdd) != self.bdd.false:
                found_positions.append(position)

        return found_positions


def build_bad_detector():
    """
    NFA for the substring BAD:
      q0 --B--> q1 --A--> q2 --D--> q3 (accept)
    q0 loops on every other byte, so BAD can start anywhere.
    """
    transitions = []

    # Stay in q0 while scanning; a B may also begin the pattern.
    for value in range(128):
        ch = chr(value)
        if ch != "B":
            transitions.append((0, ch, 0))

    transitions.extend([
        (0, "B", 0),  # keep scanning for later occurrences
        (0, "B", 1),  # also start matching BAD
        (1, "A", 2),
        (2, "D", 3),
    ])

    # Once the pattern has matched, retain the accepting state.
    for value in range(128):
        transitions.append((3, chr(value), 3))

    return NFAOBDD(
        num_states=4,
        transitions=transitions,
        start_state=0,
        accepting_states={3},
    )


def main():
    detector = build_bad_detector()

    samples = [
        "Hello network",
        "GET /BAD-request HTTP/1.1",
        "normal traffic",
        "xxBADyy",
    ]

    print("NFA-OBDD demonstration: detecting the substring 'BAD'")
    print("-" * 58)

    for sample in samples:
        # Create a fresh automaton for each independent sample.
        detector = build_bad_detector()
        positions = detector.search(sample)
        if positions:
            print(f"[MATCH] {sample!r}  (match ends at positions {positions})")
        else:
            print(f"[NO MATCH] {sample!r}")


if __name__ == "__main__":
    main()
