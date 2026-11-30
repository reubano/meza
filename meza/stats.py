#!/usr/bin/env python
# vim: sw=4:ts=4:expandtab

"""Statistics functions."""


def mean(values):
    """Calculates the mean of the values, skipping `None`s.

    Examples:
        >>> mean([1, 2, 3, 4, 4])
        2.8
    """
    non_nones = [x for x in values if x is not None]
    return sum(non_nones) / len(non_nones)
