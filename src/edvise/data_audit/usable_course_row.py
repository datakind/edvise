"""Public path for the shared usable-course-row filter.

The implementation lives next to the ``MISSING`` sentinel helper in
:mod:`edvise.utils.data_cleaning`. edvise-api imports
:func:`select_usable_course_rows` from here when listing inference terms.
"""

from edvise.utils.data_cleaning import select_usable_course_rows

__all__ = ["select_usable_course_rows"]
