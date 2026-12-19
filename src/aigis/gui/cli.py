"""Launch the optional local application without changing the chemical CLI."""
import argparse
import json
import os
import threading
import webbrowser
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--demo', action='store_true', help='Explicit synthetic examples; no binding predictions')
    source.add_argument('--reference', type=Path, help='External AIGIS reference bundle')
    source.add_argument('--config', type=Path, help='JSON with a reference path, relative to the JSON file')
    parser.add_argument('--compact', type=Path, help='Installed compact CPU model directory')
    parser.add_argument('--transfer', type=Path, help='Installed paired CPU model directory')
    parser.add_argument('--fusion', type=Path, help='Installed Fusion CPU model directory')
    parser.add_argument('--expanded', type=Path, help='Installed optional expanded CPU model directory')
    parser.add_argument('--compact-general', action='store_true',
                        help='Use the original compact General ranking even with both bundles')
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--open-browser', action='store_true')
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        parser.error('Port must be between 1024 and 65535')
    reference = args.reference
    if args.config:
        try:
            config = json.loads(args.config.read_text(encoding='utf-8'))
            value = config['reference']
            if not isinstance(value, str) or not value:
                raise ValueError('reference must be a nonempty path')
            reference = (args.config.resolve().parent / value).resolve()
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error('Invalid launch configuration: ' + str(error))
    if (args.demo or reference) and (args.compact or args.transfer or args.expanded or args.fusion):
        parser.error('Choose local bundles, a separate reference or demo mode.')
    if not args.demo and reference is None and not (args.compact or args.transfer or args.expanded or args.fusion):
        args.compact = os.environ.get('AIGIS_COMPACT_DIR')
        args.transfer = os.environ.get('AIGIS_TRANSFER_DIR')
        args.fusion = os.environ.get('AIGIS_FUSION_DIR')
        args.expanded = os.environ.get('AIGIS_EXPANDED_DIR')
        if not (args.compact or args.transfer or args.expanded or args.fusion):
            parser.error('Supply --compact, --transfer, --expanded, --fusion, --reference, --config or --demo.')
    from .web import create_app
    if args.compact_general and not args.compact:
        parser.error('--compact-general requires an installed compact model.')
    app = create_app(demo=args.demo, reference=reference, compact=args.compact, transfer=args.transfer, expanded=args.expanded, fusion=args.fusion,
                     general_mode='compact' if args.compact_general else 'auto')
    if args.open_browser:
        threading.Timer(1, lambda: webbrowser.open(f'http://127.0.0.1:{args.port}/')).start()
    app.run(host='127.0.0.1', port=args.port, debug=False, use_reloader=False, threaded=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
