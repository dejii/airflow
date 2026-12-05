# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""
Converters for the rendered result of a :class:`~airflow.sdk.StringTemplate` or :class:`~airflow.sdk.FileTemplate`.

A template always renders to a string. Pass one of these as ``converter=`` to turn that
string into a native Python value::

    StringTemplate("{{ ds }}", converter=converters.date)

Any other callable that takes one string also works. These are named module-level
functions so the serialized Dag and the UI can show them by name.
"""

from __future__ import annotations

import ast
import builtins
import datetime as _dt
import json as _json
from typing import Any

__all__ = ["bool", "date", "datetime", "float", "int", "json", "literal_eval"]

_TRUE = frozenset({"true", "yes", "on", "1"})
_FALSE = frozenset({"false", "no", "off", "0"})


def json(value: str) -> Any:
    """Parse the rendered string as JSON (``json.loads``)."""
    return _json.loads(value)


def literal_eval(value: str) -> Any:
    """Parse the rendered string as a Python literal (``ast.literal_eval``)."""
    return ast.literal_eval(value)


def date(value: str) -> _dt.date:
    """Parse the rendered string as an ISO 8601 date, such as ``2026-12-05``."""
    return _dt.date.fromisoformat(value.strip())


def datetime(value: str) -> _dt.datetime:
    """Parse the rendered string as an ISO 8601 datetime, such as ``2026-12-05T00:00:00+00:00``."""
    return _dt.datetime.fromisoformat(value.strip())


def int(value: str) -> builtins.int:
    """Parse the rendered string as an integer."""
    return builtins.int(value)


def float(value: str) -> builtins.float:
    """Parse the rendered string as a float."""
    return builtins.float(value)


def bool(value: str) -> builtins.bool:
    """
    Parse the rendered string as a boolean.

    Accepts ``true``/``false``, ``yes``/``no``, ``on``/``off`` and ``1``/``0``, in any case.
    Anything else raises :class:`ValueError`, so ``"False"`` never becomes ``True``.
    """
    normalized = value.strip().lower()
    if normalized in _TRUE:
        return True
    if normalized in _FALSE:
        return False
    raise ValueError(f"Cannot convert {value!r} to bool")
