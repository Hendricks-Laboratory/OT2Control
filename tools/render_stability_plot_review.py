'''Render final stability figures from a saved immutable review bundle.

This command is intentionally plotting-only. It does not import the
controller, contact a reader, initialize a robot, or modify the saved run.
'''

from __future__ import print_function

import argparse
import os
import sys


REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, REPOSITORY_ROOT)

from auto_stability_plot_review import render_stability_plot_review_bundle


def main():
    parser = argparse.ArgumentParser(
        description='Render Auto-RTG stability figures from saved review inputs.'
    )
    parser.add_argument('input_json', help='stability_plot_review_input.json')
    parser.add_argument('output_dir', help='empty or new review output directory')
    arguments = parser.parse_args()
    if os.path.exists(arguments.output_dir):
        raise SystemExit(
            'Refusing to overwrite an existing review output directory: {}'.format(
                arguments.output_dir
            )
        )
    os.makedirs(arguments.output_dir)
    paths = render_stability_plot_review_bundle(
        arguments.input_json, arguments.output_dir
    )
    print('Rendered {} stability review figure(s) under {}.'.format(
        len(paths), arguments.output_dir
    ))


if __name__ == '__main__':
    main()
