"""Two-sided paired bootstrap for held-out loss (supervisor review, point 7).

Earlier tables reported p = P(bootstrap difference > 0), a one-sided "probability of direction", so a clear
improvement showed p = 1.000. This reports the two-sided bootstrap p = 2 * min(P(d <= 0), P(d >= 0)),
floored at 1 / N_BOOTSTRAP, for the per-example and the token-weighted held-out loss.
Output: results/full_run/heldout_two_sided.csv
"""
import numpy as np
import pandas as pd

N_BOOTSTRAP, SEED = 10_000, 42
PAIRS = [("A", "B"), ("C", "B"), ("D", "B"), ("E", "B"), ("F", "B"), ("base", "B"), ("C", "E")]

d = pd.read_csv("results/full_run/heldout_per_example.csv")
L = d.pivot(index="id", columns="model", values="loss")
W = d.pivot(index="id", columns="model", values="response_tokens")
assert (W.nunique(axis=1) == 1).all(), "token counts must match across models"
w = W.iloc[:, 0].to_numpy()
S = np.random.default_rng(SEED).integers(0, len(L), size=(N_BOOTSTRAP, len(L)))


def p_two(boot):
    return max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / N_BOOTSTRAP)


rows = []
for a, b in PAIRS:
    la, lb = L[a].to_numpy(), L[b].to_numpy()
    diff = la - lb
    boot = diff[S].mean(1)
    tw = ((la - lb) * w)[S].sum(1) / w[S].sum(1)
    rows.append({"model": a, "ref": b,
                 "loss_diff": round(diff.mean(), 4), "loss_ci_low": round(np.quantile(boot, .025), 4),
                 "loss_ci_high": round(np.quantile(boot, .975), 4), "loss_p_two_sided": round(p_two(boot), 4),
                 "tokwt_diff": round(((la - lb) * w).sum() / w.sum(), 4), "tokwt_ci_low": round(np.quantile(tw, .025), 4),
                 "tokwt_ci_high": round(np.quantile(tw, .975), 4), "tokwt_p_two_sided": round(p_two(tw), 4)})
out = pd.DataFrame(rows)
out.to_csv("results/full_run/heldout_two_sided.csv", index=False)
print(out.to_string(index=False))
c_vs_b = out[(out.model == "C") & (out.ref == "B")].iloc[0]
assert c_vs_b.tokwt_p_two_sided > 0.05 and c_vs_b.loss_p_two_sided < 0.001   # C ties B token-weighted, loses per example

# Is the negative result a code artifact? The same test on the 400 non-code held-out rows.
dom = d.drop_duplicates("id").set_index("id")["domain"].reindex(L.index)
nc = L[dom != "code"]
S_nc = np.random.default_rng(SEED).integers(0, len(nc), size=(N_BOOTSTRAP, len(nc)))
nc_rows = []
for a in ["A", "C", "D", "E", "F"]:
    diff = (nc[a] - nc["B"]).to_numpy()
    boot = diff[S_nc].mean(1)
    nc_rows.append({"model": a, "ref": "B", "n": len(nc), "loss_diff": round(diff.mean(), 4),
                    "ci_low": round(np.quantile(boot, .025), 4), "ci_high": round(np.quantile(boot, .975), 4),
                    "p_two_sided": round(p_two(boot), 4)})
nc_out = pd.DataFrame(nc_rows)
nc_out.to_csv("results/full_run/heldout_noncode_two_sided.csv", index=False)
print(nc_out.to_string(index=False))
assert (nc_out[nc_out.model != "A"].ci_low > 0).all()   # every selection arm loses to random on non-code rows too
