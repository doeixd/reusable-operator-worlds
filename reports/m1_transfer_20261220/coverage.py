"""Post-hoc finite-set diagnostic only. No choices flow back to the learner."""
from itertools import product
import json

import numpy as np
from row.rotated_world import rotated_library
from row.world import Program, WorldConfig
from score import HERE, read, require, score


def main():
    doc = read(HERE / 'transfer.json')
    require(doc['commit'] == '60ad8f07f4bf28caa93396aea7ee145bc68ebc82', 'commit')
    require(score(doc) == read(HERE / 'score.json'), 'score mismatch')
    source = read(HERE.parent / 'm1_affine_20261220/result.json')
    bank = np.asarray(source['orders'][0]['arms']['diverse']['maps'])
    maps = [np.column_stack((m,np.eye(17)[:, -1])) for m in bank]
    matrices = np.stack([(a @ b @ c)[:, :16] for a,b,c in product(maps, repeat=3)])
    teacher = rotated_library(WorldConfig(seed=83))
    rows = []
    for item in doc['rows']:
        q = np.random.default_rng([6451,83,item['pair']]).normal(size=(384,16))[128:]
        v = Program(tuple(map(int,item['program']))).execute(teacher,q)
        predictions = np.c_[q,np.ones(256)] @ matrices
        losses = np.sum((predictions-v)**2,axis=(1,2)) / np.sum((v-v.mean(0))**2)
        require(losses.shape == (216,) and np.isfinite(losses).all(), 'candidates')
        i = np.ravel_multi_index(item['whole']['route'], (6,6,6))
        require(abs(losses[i]-item['whole']['query_nmse']) < 1e-12, 'execution')
        rows.append(dict(pair=item['pair'],side=item['side'],passing=int((losses<.20).sum()),
                         minimum=float(losses.min())))
    print(json.dumps(rows,indent=1,allow_nan=False))


if __name__ == '__main__':
    main()
