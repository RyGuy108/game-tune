# game-tune

Tuning and audit tools for two kinds of game where the numbers are the product: learning games that have to pick the right next question, and digital card packs that have to pay out what they promise.

The two sound unrelated, but they share a core. Both serve a player one draw at a time from a table of outcomes, both promise the player something about that table (questions at your level; a stated return and stated odds), and both drift away from the promise quietly as the world changes: the player gets better, the card prices move. game-tune measures the gap and says how to close it.

No dependencies, Python 3.9 or newer.

```
pip install .
python examples/make_examples.py      # writes examples/data/
```

## Learning games

A level-based math game serves every student the same sequence. Students who are ahead spend most of their time on questions they already know; students who are behind hit a wall. The fix used by adaptive learning systems is the Elo method (Pelanek 2016, Computers & Education): every student has a skill estimate per topic and every question a difficulty, the chance of a right answer is logistic(skill minus difficulty), and both move after each answer by a step that shrinks as evidence builds up. Questions are then picked so the predicted chance of success is near a target (75% by default), which keeps practice in the range where students learn most.

`learn fit` replays an answer log (CSV with learner, item, skill, correct, grade, t), estimates every question's real difficulty, shows how much of each grade's time went to questions they were almost sure to get right, and flags questions that nearly everyone gets right or wrong, with a confidence range so a question isn't flagged on a handful of answers.

```
$ game-tune learn fit examples/data/attempts.csv
21000 answers, 70 questions, 300 learners. Prediction log loss 0.394 (0.693 is a coin flip).

By grade (replayed in time order):
  grade     answers   right  in 60-90%  over 90%
  4            2205   65.7%      62.3%     11.8%
  5            2205   72.6%      67.7%     18.1%
  6            2205   80.6%      68.1%     22.3%
  7            2205   85.9%      64.3%     29.7%
  8            2205   91.9%      58.5%     40.3%
  9            2250   95.1%      48.9%     50.6%

Questions to look at (6 of 70 with 30+ answers):
  too easy mult-00   multiplication  99.0% right of 300  (range 97.1% to 99.7%)
  too easy mult-08   multiplication  98.7% right of 300  (range 96.6% to 99.5%)
  too easy equa-16   equations       97.7% right of 300  (range 95.3% to 98.9%)
  too easy frac-08   fractions       97.3% right of 300  (range 94.8% to 98.6%)
  too easy frac-00   fractions       95.3% right of 300  (range 92.3% to 97.2%)
  too easy equa-17   equations       95.0% right of 300  (range 91.9% to 96.9%)
```

`learn simulate` runs simulated students through a fixed question order and through adaptive picking, with the same students and questions:

```
$ game-tune learn simulate
order       answers   right  in 60-90% range  difficulty recovered  mastered
fixed         12000   69.7%            50.7%                  0.56      3.5%
adaptive      12000   76.4%            77.8%                  0.96     25.0%
```

"In 60-90% range" is the share of answers where the student's true chance was in that band. "Difficulty recovered" is the correlation between the model's estimate and each question's true difficulty: a fixed order shows each student only the questions at their point in the sequence, so it learns less about the rest.

## Card packs

A pack is a price plus a table of cards, each with a market value and odds (`"p"`, a weight, or `"odds": "1 in 500"`), plus the site's fees. See `examples/pack.json`.

`packs ev` gives the expected value of a pull and what a player actually gets back after selling cards back (sell-back fee, then withdrawal fee) or shipping them, the chance one pull is worth the price, and how much of the value sits in each tier. If the pack states a return (`"claimed_rtp": 1.0` for "100% expected return"), it says whether the table supports it.

```
$ game-tune packs ev examples/pack.json
$25 pack at 25.00
  average pull worth 26.75: 107.0% of the price  matches the claim
  sold back and cashed out: 98.6% (site keeps 1.4%)
  shipped home: 87.0%
  chance a pull is worth the price or more: 30.0%; typical pull 14.00
  tier              odds  avg value  share of value
  chase         1 in 500    1300.00            9.7%
  big            1 in 56     220.00           14.8%
  hit            1 in 12      67.50           20.2%
  mid           1 in 5.0      29.25           21.9%
  common        1 in 1.4      12.77           33.4%
```

`packs retune` takes today's card prices. When prices fall, a pack that returned 100% last week quietly returns less. It shows the new numbers and computes new odds that bring the return back to the target with the smallest possible change (an exponential tilt: each card's odds are multiplied by exp(λ × value), so cards keep their order of likelihood and no card becomes impossible). It refuses if any card would move by more than 3x.

```
$ game-tune packs retune examples/pack.json --prices examples/prices.json
$25 pack at today's prices
  average pull worth 24.81: 99.2% of the price  BELOW the claimed return
  sold back and cashed out: 91.4% (site keeps 8.6%)
  shipped home: 79.2%
  chance a pull is worth the price or more: 30.0%; typical pull 14.00
  tier              odds  avg value  share of value
  chase         1 in 500     850.00            6.9%
  big            1 in 56     190.00           13.8%
  hit            1 in 12      63.75           20.6%
  mid           1 in 5.0      28.25           22.8%
  common        1 in 1.4      12.77           36.0%

New odds for 100.0%:
  card            value      old odds      new odds   change
  Common A        10.00      1 in 5.0      1 in 5.0    -0.1%
  Common B        12.00      1 in 5.6      1 in 5.6    -0.1%
  Common C        14.00      1 in 5.9      1 in 5.9    -0.1%
  Common D        16.00      1 in 6.7      1 in 6.7    -0.1%
  Mid A           25.00     1 in 12.5     1 in 12.5    +0.0%
  Mid B           30.00     1 in 14.3     1 in 14.3    +0.0%
  Mid C           31.00     1 in 20.0     1 in 20.0    +0.1%
  Hit A           60.00     1 in 20.0     1 in 19.9    +0.3%
  Hit B           70.00     1 in 33.3     1 in 33.2    +0.4%
  Big A          190.00     1 in 55.6     1 in 54.7    +1.5%
  Chase A        850.00    1 in 500.0    1 in 464.7    +7.6%

  average pull worth 25.00: 100.0% of the price  matches the claim
  sold back and cashed out: 92.1% (site keeps 7.9%)
  shipped home: 80.0%
  chance a pull is worth the price or more: 30.1%; typical pull 14.00
```

`packs audit` checks a log of real pulls against the published odds: a chi-square test over tiers (pooling tiers with fewer than 5 expected pulls), plus an exact binomial test per tier, so a rare tier that comes up too seldom is caught even when the overall test can't see it. Exit code 2 on a mismatch, for a nightly job.

```
$ game-tune packs audit examples/pack.json examples/data/pulls.csv
19839 pulls: pulls do not match the published odds (chase).
chi-square 18.1 on 4 degrees of freedom, p = 0.0012

tier        published  observed  count  expected        p
chase           0.20%     0.10%     19      39.7 0.000437
big             1.80%     1.73%    343     357.1    0.471
hit             8.00%     7.53%   1494    1587.1   0.0144
mid            20.00%    19.98%   3963    3967.8    0.936
common         70.00%    70.67%  14020   13887.3   0.0401
```

`packs verify` checks provably fair roll records. Before the pull the site publishes sha256(server seed); the player supplies a client seed; the roll is HMAC-SHA256(server seed, "client seed:nonce") read as a number from 0 to 1 and mapped onto the odds table. After the seed is revealed anyone can recompute every pull.

```
$ game-tune packs verify examples/pack.json examples/data/rolls.jsonl
50 rolls checked, 1 failed.
  nonce 31: roll gives Common B, site awarded Common A
```

`packs stock` is for packs drawn from real cards in a vault. Then the odds are the stock counts, and every pull changes them. It simulates pulls with no restock and shows how far the return can move.

```
$ game-tune packs stock examples/pack_stock.json --pulls 200
Return on stock now 107.0%. After 200 pulls with no restock: median 109.4%, 90% of the time between 91.9% and 120.3%; 35.0% chance it falls 5 points or more.
```

`limits` flags players who go over a daily or weekly spending limit (or their own limit), and fast losing streaks: many pulls in a few minutes while down a set amount. Trading card repack businesses are under growing legal attention in the US (a National Law Review piece from August 2026 points to California Penal Code 319.3), and published odds, accurate pricing and spending limits are the protections most often recommended.

```
$ game-tune limits examples/data/pulls.csv
4 flags for 3 players.
  2026-12-04T17:12:00  p007      over day limit      spent 225.00 in a day, limit 200.00
  2026-12-05T05:12:00  p019      over day limit      spent 225.00 in a day, limit 200.00
  2026-12-07T05:08:00  p042      over day limit      spent 225.00 in a day, limit 200.00
  2026-12-07T05:09:00  p042      fast losing streak  10 pulls in 9 min, down 118.00
```

## Tests

```
python -m unittest discover -s tests -t . -v
```

## License

MIT
