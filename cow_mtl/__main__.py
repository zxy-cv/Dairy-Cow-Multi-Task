import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog='python -m cow_mtl')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('train', 'infer', 'test'):
        action = commands.add_parser(name, aliases=['evaluate'] if name == 'test' else [])
        action.set_defaults(command=name)
        action.add_argument('--upstream',
                            required=True,
                            help='O²-RT-DETR source checkout')
        action.add_argument('--config',
                            default=str(
                                Path(__file__).resolve().parents[1] /
                                'configs/cow_mtl.py'))
        action.add_argument('--out', required=True)
        action.add_argument('--size',
                            type=int,
                            default=640,
                            help='Padded square size, 640 for the paper model')
        if name in ('train', 'test'):
            action.add_argument('--data', required=True)
        if name == 'train':
            init = action.add_mutually_exclusive_group(required=True)
            init.add_argument('--init', help='Shared Epoch 0 checkpoint')
            init.add_argument('--random-init',
                              action='store_true',
                              help='Train without the paper initialization')
            action.add_argument('--epochs', type=int, default=24)
            action.add_argument('--max-batches',
                                type=int,
                                help='Cap steps per epoch for a smoke run')
            action.add_argument('--workers', type=int, default=4)
        else:
            action.add_argument('--checkpoint', required=True)
            action.add_argument('--weights',
                                choices=('ema', 'raw'),
                                default='ema')
            action.add_argument('--device', default='cuda:0')
        if name == 'infer':
            action.add_argument('--image', required=True)
            action.add_argument('--score', type=float, default=0.5)
            action.add_argument(
                '--gallery-data',
                help='Optional labeled dataset root for identity matching')
    args = parser.parse_args()
    if args.size < 96 or args.size % 32:
        parser.error('--size must be at least 96 and a multiple of 32')
    if args.command == 'train' and (args.epochs < 1 or args.workers < 0 or
                                    (args.max_batches is not None
                                     and args.max_batches < 1)):
        parser.error('Invalid training epoch, worker, or batch count')
    if args.command == 'infer' and not 0 <= args.score <= 1:
        parser.error('--score must be in [0, 1]')
    from .runtime import run
    run(args)


if __name__ == '__main__':
    main()
