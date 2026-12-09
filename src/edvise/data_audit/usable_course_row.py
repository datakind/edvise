"""Public path for the shared usable-course-row filter.

The implementation lives next to the ``MISSING`` sentinel helper in
:mod:`edvise.utils.data_cleaning`. edvise-api should import
:func:`drop_missing_course_identifiers` from here when listing inference
terms, so the term list and validation use the same rows.
"""

from edvise.utils.data_cleaning import drop_missing_course_identifiers

__all__ = ["drop_missing_course_identifiers"]
