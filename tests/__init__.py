# vim: sw=4:ts=4:expandtab
"""Provides application unit tests."""


def setup_package():
    """Database context creation."""
    global initialized
    initialized = True
    print("Test Package Setup\n")


def teardown_package():
    """Database context removal."""
    global initialized
    initialized = False
    print("Test Package Teardown\n")
