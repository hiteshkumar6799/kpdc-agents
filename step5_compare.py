"""STEP 5. Measure both designs on the same requests against the true answers, then decide: one agent or a team?
Run: python step5_compare.py"""
import warnings; warnings.filterwarnings("ignore")
import os
import evalkit, team

provider = team.connect()
N = int(os.environ.get("REAL_SCORE_N", 3))
print(f"== Step 5. {N} requests, two designs")
rows = []
ALL = evalkit.scenarios()                                               # 14 requests with known true answers
for request in ([ALL[0], ALL[3], ALL[6]] + ALL[1:3] + ALL[4:6] + ALL[7:])[:N]:        # the first three: one that can be met, one too urgent, one too costly
    truth = evalkit.oracle(evalkit.parse_request(request))[0]          # the true answer: tries every stock line and every quote
    one, many = team.run_single(request), team.run_team(request)
    rows.append((evalkit.correct(one["final"], request), evalkit.correct(many["final"], request), one, many))
    print(f"  request {len(rows)}: true answer = {truth:10s} | one agent: {'right' if rows[-1][0] else 'WRONG'} | team: {'right' if rows[-1][1] else 'WRONG'}")
print(f"{'design':12s} correct   model calls   characters sent   (averages for one request)")
for label, k in (("one agent", 2), ("team", 3)):
    right = sum(r[k - 2] for r in rows)
    print(f"{label:12s} {right} of {N}    {sum(r[k]['model_calls'] for r in rows) / N:>8.1f}   {sum(r[k]['chars'] for r in rows) / N:>13,.0f}")
print("If both are right as often, accuracy does not decide. What the team buys is elsewhere: who may touch what (Step 2b and 4c),")
print("a failure that stays in one worker (Step 4d), and work that different people can own. What it costs is in the two right-hand columns.")
print(f"This is ONE run on {N} requests ({provider}). A claim needs many runs.")
