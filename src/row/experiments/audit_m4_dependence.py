"""Pre-launch sensitivity of M4's two stream-rate scenarios to world clustering.

Only the latent FCYC work indicators are clustered. Given a world's work
probability, its three streams are conditionally independent. Other variables
follow the frozen null_point_eight and effect_point_nine_five samplers.
No world generation, fitting or read access to experimental cells.
"""
import json
from math import comb
from pathlib import Path


def world_pmf(p, rho):
    """Number of working streams in a world. rho is their pairwise correlation."""
    if not 0 <= rho <= 1 or not 0 < p < 1:
        raise ValueError('invalid correlation or work probability')
    if rho == 0:
        return [comb(3, k) * p**k * (1-p)**(3-k) for k in range(4)]
    if rho == 1:
        return [1-p, 0, 0, p]
    # Beta-binomial with concentration (1-rho)/rho.
    c = (1-rho)/rho
    a, b = p*c, (1-p)*c
    den = c*(c+1)*(c+2)
    return [b*(b+1)*(b+2)/den, 3*a*b*(b+1)/den, 3*a*(a+1)*b/den, a*(a+1)*(a+2)/den]


def confirmation(p, rho, q=.97):
    """Evaluate the positive label by summing over the number of working streams."""
    pmf = world_pmf(p, rho)
    total = [1.]
    for _ in range(10):
        nxt = [0.] * (len(total)+3)
        for i, mass in enumerate(total):
            for j, prob in enumerate(pmf):
                nxt[i+j] += mass*prob
        total = nxt
    # All streams form, INC solves zero tasks, so >=28 solves implies >=28 gains.
    # A nonworking stream cannot be harmed (p_h=0). Among k workers, exactly
    # two failed solves can veto confirmation only when both are CYC solves.
    s = sum(comb(48, i) * q**i * (1-q)**(48-i) for i in range(39, 49))
    return sum(total[k] * comb(k, f) * s**(k-f) * (1-s)**f *
               (1-(.7*s)**2 if f == 2 else 1)
               for k in range(28, 31) for f in range(k-28+1))


def audit():
    grid = (0, .025, .05, .1, .25, .5, .75, 1)
    return {'model': 'independent worlds, beta-binomial work indicators, 10 x 3 streams',
            'within_world_work_correlation': [
                {'rho': r, 'null_point_eight': confirmation(.8, r),
                 'effect_point_nine_five': confirmation(.95, r)} for r in grid]}


if __name__ == '__main__':
    out = Path('reports/m4_sealed_design/dependence.json')
    tmp = out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(audit(), indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    tmp.replace(out)
