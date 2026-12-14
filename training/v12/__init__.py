"""Hold-aware generator. Shares the frozen v1.1 inference weights."""

VERSION = "v1.2.6"
# At 300 ticks/s, reserve the releasing hand for an additional 40 ms.
# This is a design margin, independent of the game's judgement window.
GRACE = 12
# An attack within 10 ms of a release is a hand-off in musical statistics.
SYNC = 3
COOLDOWN = 309
RAPID = 36
TRAVEL_WINDOW = {"BSC": 70, "ADV": 60, "EXT": 54}
