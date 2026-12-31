# Check 5, Relocate dense: confirmatory test

Written 2026-12-27, before the run's data existed.

Exploratory result that prompted the test (1,500 episodes a side, C reset
seeds 0 to 1,499, package key 7): Warp's mean return was 0.26 above C's
(4.3% of C's mean), 90% interval [-0.135, 0.656] against a margin of
+-0.302. No difference was detected and equivalence was not shown. The
measured cv was 1.08.

Test, decided by the owner on 2026-12-27:

- Data: fresh draws. C reset seeds and action seeds 200,000 to 207,999;
  package key 9. (A 200-episode smoke run of the script used seeds from
  100,000 and key 8, so the run moved to an unused block.) 8,000 episodes a side under uniform random actions in
  [-1, 1], for the registry's 200 steps.
- Sample size: n = (2.93 sqrt(cv_a^2 + cv_b^2) / 0.05)^2 with cv 1.08 on
  both sides, 80% power when the sides do not differ.
- Claim: the mean episode return is equivalent within +-5% of C's mean
  return. TOST at alpha 0.05: Welch's 90% interval of Warp minus C inside
  the margin.
- Reading: inside the margin confirms equivalence. An interval that
  excludes 0 and crosses the margin is a detected difference. Anything
  else stays undecided.
- Diagnostics, exploratory only, per episode: the distance term
  (-0.1 |palm - object| summed), the steps with the object lifted (above
  0.04 m) and the success.

## Result

Run 2026-12-27 (`relocate-episodes-4.2-warp.txt`): **equivalence
confirmed.** Warp's mean return -6.007 against C's -6.008, Warp minus C
90% interval [-0.167, 0.169], inside the margin of +-0.300.

Exploratory parts, Warp minus C (90% interval): distance term
[-0.162, 0.129]; steps with the object lifted [-0.095, 0.353]; success
rate 0.0021 against 0.0018, [-0.0008, 0.0015]. The cv on the fresh C
episodes was 0.99.
