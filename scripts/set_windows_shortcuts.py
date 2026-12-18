"""Point this user's Observer shortcuts to a verified local build."""
import argparse
import os
from pathlib import Path

from observer.update_install import update_shortcut, upgrade_arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('app', type=Path, help='Directory containing the verified Observer.exe')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--no-profile', action='store_true')
    parser.add_argument('--launch', action='store_true', help='Open the updated shortcut')
    args = parser.parse_args()
    app = args.app.resolve()
    if not (app/'Observer.exe').is_file():
        parser.error(f'Observer.exe was not found in {app}')
    paths = update_shortcut(app, upgrade_arguments(args))
    if not paths:
        parser.error('No matching Windows shortcuts could be updated')
    for path in paths:
        print(path)
    if args.launch:
        os.startfile(paths[0])


if __name__ == '__main__':
    main()
