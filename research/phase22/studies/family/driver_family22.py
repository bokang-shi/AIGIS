"""Offline entry point replacing the original deployment-specific worker dispatcher."""

from family_bindings import launch

if __name__ == '__main__':
    launch('family')
