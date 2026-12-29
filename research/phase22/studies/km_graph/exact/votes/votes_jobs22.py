"""Two development cohorts, one scheduled stage at a time, no changes to existing fit trees."""

import argparse
from threadpoolctl import threadpool_limits
import votes22 as model
import test_votes22


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('fit', 'read', 'test'))
    parser.add_argument('bindingdb')
    parser.add_argument('biosnap')
    parser.add_argument('--votes', nargs=2)
    parser.add_argument('--reference', nargs=2)
    parser.add_argument('--series', default='votesA')
    parser.add_argument('--output', default='votesReadA')
    args = parser.parse_args()
    with threadpool_limits(1):
        model.diagnostic()
        test_votes22.run()
        if args.stage == 'test':
            return
        for i, tag in enumerate(('bindingdb', 'biosnap')):
            source = getattr(args, tag)
            if args.stage == 'fit':
                model.run(tag, args.series, source, model.b.THREADS)
                del model.VIEWS, model.DATA
            else:
                import votes_read22 as read

                read.audit(tag, args.series, args.votes[i], source, args.reference[i], args.output)
                del read.VIEWS, read.f.SCORES, read.f.DATA


if __name__ == '__main__':
    run()
