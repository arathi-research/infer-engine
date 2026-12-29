"""Screen lazy repository loading from two frozen studies, without inference."""
import argparse
import json
from pathlib import Path

import deep256_lazy_inputs as inputs
import deep256_lazy_score as scoring
import deep256_lazy_sources as sources
from deep256_panel import Invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('full_root', type=Path, help='historical epoch 43 directory')
    parser.add_argument('direct_root', type=Path, help='public 89 directory')
    args = parser.parse_args()
    try:
        bundle = sources.load(args.full_root, args.direct_root)
        bindings = inputs.render(bundle)
        report = dict(sources=bundle['hashes'], inputs=bindings, result=scoring.score(bundle), deployment=False)
        print(json.dumps(report, sort_keys=True, allow_nan=False))
    except (Invalid, OSError, ImportError, ValueError, LookupError) as exc:
        raise SystemExit('offline evidence rejected: ' + type(exc).__name__) from None


if __name__ == '__main__':
    main()
